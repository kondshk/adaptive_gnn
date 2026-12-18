"""R1 paired trajectory replay. Run with python -B replay.py [repository].
Writes compact local traces in V6_RESULTS/R1. Uses only the two held-out
headline datasets, stored outcome vectors, and existing seed 0-4 checkpoints.
"""
from pathlib import Path
from copy import copy
import sys
import json
import time
import hashlib
import platform

import numpy as np
import torch
from torch_geometric.loader import DataLoader
import torch_geometric

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
sys.dont_write_bytecode = True
import os
repo = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
out = Path(os.environ.get("V6_RESULTS", repo / "runs/v6")) / "R1"
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(repo))
import audit_mechanism as mech
from gnn_pipeline.gnn_model import TannerGNN

torch.set_num_threads(2)
start = time.monotonic()
h = mech.H.Harness()
steps = 100


def rank2(x):
    a = x.copy()
    r = 0
    for col in range(a.shape[1]):
        piv = np.flatnonzero(a[r:, col])
        if len(piv):
            a[[r, r+piv[0]]] = a[[r+piv[0], r]]
            rows = np.flatnonzero(a[:, col])
            a[rows[rows != r]] ^= a[r]
            r += 1
    return r


def subset(s, indices):
    small = copy(s)
    for key in ("llr", "syn", "ze", "xe", "pv"):
        setattr(small, key, getattr(s, key)[indices])
    small.shots = len(indices)
    return small


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace(s, correction, length):
    # Record unsatisfied checks and component outcome, by iteration, for both CSS halves.
    # -1 = matching syndrome but logical error, 0 = correct, >0 = check mismatches.
    hx, hz, lx, lz = h.code
    llr = torch.from_numpy(np.outer(s.llr, np.ones(h.n, np.float32)))
    if correction is not None:
        llr += correction
    result = {}
    for key, H, L, actual, synd in [
        ("z", hx, lx, s.ze, s.syn[:, :h.mx]),
        ("x", hz, lz, s.xe, s.syn[:, h.mx:]),
    ]:
        actual = actual.astype(np.uint8)
        assert np.array_equal((actual @ H.T) & 1, synd)
        dec = mech.MinSumBPDecoder(H, max_iter=length, alpha=mech.H.BP_ALPHA)
        states, changes = [], []
        # Reuse trajectories for bit-identical BP inputs, particularly the X
        # component. Score each against its own true error, even for ties.
        inputs = np.hstack([synd, llr.numpy()])
        if correction is None:
            _, take, inv = np.unique(inputs, axis=0, return_index=True, return_inverse=True)
            inv = inv.ravel()
        else:
            take = inv = np.arange(s.shots)
        for lo in range(0, len(take), 512):
            ix = take[lo:lo+512]
            with torch.no_grad():
                hd = mech.trace(dec, torch.from_numpy(synd[ix]), llr[ix], length)
            # H and L may have dependent rows. Each logical mismatch is counted once per shot.
            # Using exact small integer sums in float32 avoids slow 8-bit matrix products.
            checks = np.vstack([H, L]).astype(np.float32)
            val = (hd.reshape(-1, h.n).astype(np.float32) @ checks.T).astype(np.uint8) & 1
            val = val.reshape(length, len(ix), -1)
            states.append(val)
            if length >= 50:
                changes.append((hd[-50:][1:] != hd[-50:][:-1]).any(2).sum(0))
        vals = np.concatenate(states, axis=1)[:, inv, :]
        unsat = (vals[:, :, :len(H)] != synd).sum(2).astype(np.int8)
        flip = (vals[:, :, len(H):] != ((actual @ L.T) & 1)).any(2)
        unsat[(unsat == 0) & flip] = -1
        result[key] = unsat.T.copy()
        if changes:
            result[key+"_changes"] = np.concatenate(changes)[inv].astype(np.uint8)
    return result


def run(split):
    s = h.splits[split]
    raw_file = repo / "data/headline_v2" / (split+".npz")
    raw = np.load(raw_file)
    for k, mat in zip(("hx", "hz", "lx", "lz"), h.code):
        assert np.array_equal(raw[k], mat)
    hx, hz, lx, lz = h.code
    for H, L, stabilizers in [(hx, lx, hz), (hz, lz, hx)]:
        assert not ((np.vstack([H, L]) @ stabilizers.T) & 1).any()
        assert rank2(np.vstack([H, L])) == h.n-rank2(stabilizers)
    assert h.n-rank2(hx)-rank2(hz) == 12
    paths = [raw_file] + [repo / "results" / sub / (split+"_failures.npz")
                          for sub in ("failure_sets", "components")]
    f, comp = [np.load(p) for p in paths[1:]]
    gkeys = [f"gnn_bp10_s{i}" for i in range(5)]
    failure = {k: f[k] for k in ["bp10", "bp100", "bposd"] + gkeys}
    print(split, "plain BP replay", flush=True)
    plain = trace(s, None, steps)
    for k, it in [("bp10", 10), ("bp100", 100)]:
        for side in ("x", "z"):
            assert np.array_equal(plain[side][:, it-1] != 0, comp[k+"_"+side])
        assert np.array_equal(f[k], comp[k+"_x"] | comp[k+"_z"])
    stash = {"bp_"+k: v for k, v in plain.items()}
    stash.update(failure)
    print("verified plain BP 10,100", round(time.monotonic()-start, 1), flush=True)
    for seed, k in enumerate(gkeys):
        ck = repo / "results/headline_v2" / f"seed{seed}_best.pt"
        paths.append(ck)
        model = TannerGNN(node_feat_dim=4, hidden_dim=32, num_mp_layers=3, dropout=0.,
                          use_film=False, use_attention=False, use_residual=True, use_layer_norm=True)
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        # All BP10 failures for comparing the correction on repaired vs unrepaired shots.
        # Also include every new GNN failure to measure losses from the same reference.
        ids = np.flatnonzero(f["bp10"] | f[k])
        small = subset(s, ids)
        corr = h.gnn_corrections(model, DataLoader(h.graphs(small), batch_size=512, shuffle=False))
        check = trace(small, corr, 10)
        for side in ("x", "z"):
            assert np.array_equal(check[side][:, 9] != 0, comp[k+"_"+side][ids]), (split, seed, side)
        assert np.array_equal(f[k], comp[k+"_x"] | comp[k+"_z"])
        changed = f["bp10"][ids] ^ f[k][ids]
        tr = trace(subset(small, changed.nonzero()[0]), corr[changed], steps)
        for side in ("x", "z"):
            assert np.array_equal(tr[side][:, :10], check[side][changed])
        stash[k+"_ids"] = ids
        stash[k+"_correction"] = corr.numpy()
        stash[k+"_discordant_ids"] = ids[changed]
        for key, v in tr.items():
            stash[k+"_"+key] = v
        print(split, seed, "verified", len(ids), "selected, traced", changed.sum(),
              round(time.monotonic()-start, 1), flush=True)
    stash["ze"] = s.ze.astype(np.uint8)
    stash["xe"] = s.xe.astype(np.uint8)
    stash["syn"] = s.syn.astype(np.uint8)
    stash["hx"], stash["hz"] = hx, hz
    stash["llr"] = s.llr
    metadata = dict(python=platform.python_version(), torch=torch.__version__,
                    numpy=np.__version__, pyg=torch_geometric.__version__, split=split,
                    sha256={str(p.relative_to(repo)): digest(p) for p in paths})
    np.savez_compressed(out / (split+"_traces.npz"), metadata=json.dumps(metadata), **stash)


if __name__ == "__main__":
    for split in ("test_p04", "test_p06"):
        run(split)
