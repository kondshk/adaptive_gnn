"""Inspect the weight-three Z subsets with each original checkpoint at T=100."""
import sys
sys.dont_write_bytecode = True
from replay import out, h, mech, np, torch, subset, DataLoader, trace
from pathlib import Path
import csv


def check():
    for split in ("test_p04", "test_p06"):
        path = out / (split+"_equal_budget.npz")
        eq = np.load(path)
        f = np.load(out / (split+"_traces.npz"))
        ze, hz = f["ze"], f["hz"]
        mask = ((ze @ hz.T == 3).any(1)) & (ze.sum(1) == 3)
        ids = np.flatnonzero(mask)
        s = subset(h.splits[split], ids)
        assert f["bp10"][ids].all() and f["bp100"][ids].all() and not f["bposd"][ids].any()
        for i in range(5):
            key = f"gnn_bp10_s{i}"
            assert f[key][ids].all()
            # Independently infer on the subset, and compare production-decoder decisions.
            model = mech.load_gnn(i)
            corr = h.gnn_corrections(model, DataLoader(h.graphs(s), batch_size=512, shuffle=False))
            ref = h.bp(s, corr=corr, iters=100)
            expected = ((eq[f"s{i}_z"] != 0) | (eq[f"s{i}_x"] != 0))[ids]
            assert np.array_equal(ref.failure, expected)
            a = trace(s, corr, 100)
            success = (a["z"] == 0) & (a["x"] == 0)
            assert np.array_equal(~success[:, -1], expected)
            print(split, i, "success at 100", ids[~expected], "ever", success.any(1).sum())
            for j, idx in enumerate(ids):
                good = np.flatnonzero(success[j])+1
                yield dict(split=split, seed=i, shot=idx, z_support=" ".join(map(str,np.flatnonzero(s.ze[j]))),
                           x_weight=int(s.xe[j].sum()), correct_at_10=int(success[j,9]),
                           correct_at_100=int(success[j,99]), first_correct=int(good[0]) if len(good) else 0,
                           correct_iterations=len(good))


if __name__ == "__main__":
    rows = list(check())
    with (out / "half_check.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
