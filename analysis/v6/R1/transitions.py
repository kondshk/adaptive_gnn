"""Compute paired transitions between correct, mismatch and wrong logical outcomes."""
import sys
sys.dont_write_bytecode = True
import csv
import json
from replay import h, torch, out, repo, trace, subset, np


def status(z, x):
    return np.where((z > 0) | (x > 0), "mismatch",
                    np.where((z < 0) | (x < 0), "wrong", "correct"))


def transitions():
    for split, p in [("test_p04", 0.04), ("test_p06", 0.06)]:
        saved = np.load(out / (split+"_traces.npz"))
        checks = json.loads((repo / "results/failure_sets" / (split+".json")).read_text())["describe"]
        for i in range(5):
            k = f"gnn_bp10_s{i}"
            ids = saved[k+"_ids"]
            assert np.array_equal(ids, np.flatnonzero(saved["bp10"] | saved[k]))
            # Only shots outside the union of failures are omitted. Both methods
            # succeeded on every omitted shot according to the stored vectors.
            d = torch.from_numpy(saved[k+"_correction"])
            result = trace(subset(h.splits[split], ids), d, 10)
            ten = np.full(len(saved[k]), "correct", dtype="U8")
            ten[ids] = status(result["z"][:, -1], result["x"][:, -1])
            assert np.array_equal(ten != "correct", saved[k])
            assert (ten == "mismatch").sum() == checks[k]["syndrome_mismatch"]
            for t in [10, 100]:
                bp = status(saved["bp_z"][:, t-1], saved["bp_x"][:, t-1])
                if t == 10:
                    gnn = ten
                else:
                    with np.load(out / (split+"_equal_budget.npz")) as extended:
                        gnn = status(extended[f"s{i}_z"], extended[f"s{i}_x"])
                categories = ["correct", "mismatch", "wrong"]
                for starting in categories:
                    yield dict(p=p, seed=i, iteration=t, plain_bp=starting,
                               **{"gnn_"+ending: ((bp==starting) & (gnn==ending)).sum()
                                  for ending in categories})


if __name__ == "__main__":
    rows = list(transitions())
    with (out / "transitions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Verified paired outcome transitions across all shots.")
