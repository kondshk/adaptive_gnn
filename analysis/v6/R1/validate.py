"""Cross-check full seed 0 against Harness.bp instead of the trace implementation."""
import sys
sys.dont_write_bytecode = True
from replay import h, mech, DataLoader, out, np

for split in ("test_p04", "test_p06"):
    path = out / (split+"_equal_budget.npz")
    assert path.is_file(), path
    data = np.load(path)
    s = h.splits[split]
    corr = h.gnn_corrections(mech.load_gnn(0), DataLoader(h.graphs(s), batch_size=512, shuffle=False))
    original = h.bp(s, corr=corr, iters=100)
    expected_synd = (data["s0_z"] > 0) | (data["s0_x"] > 0)
    expected_fail = (data["s0_z"] != 0) | (data["s0_x"] != 0)
    print(split, "seed 0", original.counts(), "failure disagreements",
          (original.failure != expected_fail).sum(), "mismatch disagreements",
          (original.syndrome_mismatch != expected_synd).sum(), flush=True)
    assert np.array_equal(original.failure, expected_fail)
    assert np.array_equal(original.syndrome_mismatch, expected_synd)
