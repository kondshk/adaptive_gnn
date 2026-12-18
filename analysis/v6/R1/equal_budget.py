"""Exploratory equal-budget extension. Run after replay.py with the same arguments.
Uses unchanged checkpoints and passes the same correction to both CSS components.
Writes bit masks at iteration 100 plus per-iteration counts for the complete test sets.
"""
import sys
sys.dont_write_bytecode = True
from replay import h, out, repo, torch, np, TannerGNN, DataLoader, time, start, trace
from replay import subset, digest, json


def compare(split):
    original = np.load(out / (split + "_traces.npz"))
    meta = json.loads(str(original["metadata"]))
    for name, sha in meta["sha256"].items():
        assert digest(repo / name) == sha
    s = h.splits[split]
    comp = np.load(repo / "results/components" / (split + "_failures.npz"))
    results = {}
    # Reuse the graphs across all five trained models. Use the published batch size.
    loader = DataLoader(h.graphs(s), batch_size=512, shuffle=False)
    for i in range(5):
        key = f"gnn_bp10_s{i}"
        ck = repo / "results/headline_v2" / f"seed{i}_best.pt"
        model = TannerGNN(node_feat_dim=4, hidden_dim=32, num_mp_layers=3, dropout=0.,
                          use_film=False, use_attention=False, use_residual=True, use_layer_norm=True)
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        corr = h.gnn_corrections(model, loader)
        # Avoid storing full trajectories of all shots in memory at once.
        parts = []
        for lo in range(0, s.shots, 2048):
            ids = np.arange(lo, min(lo+2048, s.shots))
            parts.append(trace(subset(s, ids), corr[ids], 100))
        both = {}
        for side in ("z", "x"):
            a = np.concatenate([t[side] for t in parts])
            assert np.array_equal(a[:, 9] != 0, comp[key+"_"+side])
            assert np.array_equal(a[original[key+"_discordant_ids"]], original[key+"_"+side])
            both[side] = a
            results[f"s{i}_{side}"] = a[:, -1]
        fail = (both["z"] != 0) | (both["x"] != 0)
        assert np.array_equal(fail[:, 9], original[key])
        results[f"s{i}_counts"] = fail.sum(axis=0)
        bp = original["bp100"]
        print(split, i, "G10 G100 BP100, paired wins losses",
              fail[:, 9].sum(), fail[:, -1].sum(), bp.sum(),
              (bp & ~fail[:, -1]).sum(), (~bp & fail[:, -1]).sum(),
              round(time.monotonic()-start, 1), flush=True)
        np.savez_compressed(out / (split + "_equal_budget.npz"), **results)


if __name__ == "__main__":
    for split in ("test_p04", "test_p06"):
        compare(split)
