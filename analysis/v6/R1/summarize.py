"""Build R1 comparison and trajectory summaries from replay.py and equal_budget.py."""
from pathlib import Path
import math
import csv
import numpy as np

import os
root = Path(os.environ.get("V6_RESULTS", Path(__file__).resolve().parents[3] / "runs/v6")) / "R1"
summary, comparisons, trajectories, features, by_iter, detailed = [], [], [], [], [], []


def write(name, rows):
    with (root / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired(p, seed, model, ref, g, b):
    wins, losses = int((b & ~g).sum()), int((g & ~b).sum())
    assert wins-losses == int(b.sum())-int(g.sum())
    row = dict(p=p, seed=seed, model=model, reference=ref, shots=len(b),
               model_failures=g.sum(), reference_failures=b.sum(),
               wins=wins, losses=losses, net_fewer_failures=wins-losses,
               relative_reduction_pct=round(100*(wins-losses)/b.sum(), 5),
               p_cc_mcnemar="", p_holm_10="")
    # The only inferential family here is all ten matched 100-iteration pairs.
    if model == "GNN-BP-100" and ref == "BP-100":
        row["p_cc_mcnemar"] = math.erfc(max(0, abs(wins-losses)-1)/math.sqrt(2*(wins+losses)))
    comparisons.append(row)


def first_hit(mask):
    return np.where(mask.any(1), mask.argmax(1)+1, 0)


def classify(f, bp):
    z = f["bp_z"]
    match = z <= 0
    labels = np.full(len(bp), "success", dtype="U18")
    labels[bp & match[:, 9]] = "wrong_logical"
    labels[bp & ~match[:, 9] & match[:, :10].any(1)] = "transient"
    labels[bp & ~match[:, :10].any(1) & match.any(1)] = "slow"
    never = bp & ~match.any(1)
    labels[never & (f["bp_z_changes"] >= 10)] = "oscillating"
    labels[never & (f["bp_z_changes"] < 10)] = "stuck"
    return labels


def analyze(split, p):
    t = np.load(root / (split+"_traces.npz"))
    f = {k: t[k] for k in t.files}
    eq = np.load(root / (split+"_equal_budget.npz"))
    b, u, o = f["bp10"], f["bp100"], f["bposd"]
    bp_ok = (f["bp_z"] == 0) & (f["bp_x"] == 0)
    match = (f["bp_z"] <= 0) & (f["bp_x"] <= 0)
    first, first_match = first_hit(bp_ok), first_hit(match)
    final_wrong = match[:, -1] & u
    assert np.array_equal(b, ~bp_ok[:, 9]) and np.array_equal(u, ~bp_ok[:, -1])
    assert np.array_equal(b, f["bp_z"][:, 9] != 0)
    label = classify(f, b)
    keys = [f"gnn_bp10_s{i}" for i in range(5)]
    g10 = np.stack([f[k] for k in keys])
    count = (~g10).sum(0)
    hard = b & u & o
    z = f["ze"].astype(bool)
    weight = z.sum(1)
    syndrome_weight = f["syn"][:, :len(f["hx"])].sum(1)
    overlap = ((f["ze"] @ f["hz"].T) == 3).any(1)
    nbrs = (f["hx"].T.astype(int) @ f["hx"].astype(int)) > 0
    np.fill_diagonal(nbrs, False)
    # Pairs of true Z errors that share at least one X check in the Tanner graph.
    shared = (((z.astype(int) @ nbrs.astype(int))*z).sum(1)//2)
    print("p", p, "joint failures", hard.sum(), "seeds succeeding 0..5", np.bincount(count[hard], minlength=6))
    plain_counts = (~bp_ok).sum(0)
    gc = np.array([eq[f"s{i}_counts"] for i in range(5)])
    for j in range(100):
        by_iter.append(dict(p=p, iteration=j+1, shots=len(b), bp_failures=plain_counts[j],
                            **{f"gnn_s{i}_failures": gc[i, j] for i in range(5)}))
    for i, k in enumerate(keys):
        g = f[k]
        z100, x100 = eq[f"s{i}_z"], eq[f"s{i}_x"]
        g100 = (z100 != 0) | (x100 != 0)
        assert gc[i, 9] == g.sum() and gc[i, -1] == g100.sum()
        for name, mask in (("BP-10", b), ("BP-100", u), ("serial BP-OSD", o)):
            paired(p, i, "GNN-BP-10", name, g, mask)
        paired(p, i, "GNN-BP-100", "BP-100", g100, u)
        paired(p, i, "GNN-BP-100", "serial BP-OSD", g100, o)
        r = b & ~g
        loss = ~b & g
        slow = r & (label == "slow")
        late = slow & (first > 10)
        unique = r & hard
        assert np.array_equal(r & (first > 10), late)
        ids = f[k+"_discordant_ids"]
        gx, gz = f[k+"_x"], f[k+"_z"]
        gok = (gx == 0) & (gz == 0)
        gfirst = np.zeros(len(b), int)
        gfirst[ids] = first_hit(gok)
        assert np.array_equal(gok[:, 9], ~g[ids]) and np.array_equal(gok[:, -1], ~g100[ids])
        summary.append(dict(
            p=p, seed=i, n=len(b), repairs=r.sum(), new_failures=loss.sum(),
            slow_total=(label=="slow").sum(), slow_repairs=slow.sum(),
            slow_bp_eventual_correct=late.sum(),
            slow_never_correct_wrong_at100=(slow & (first==0) & final_wrong).sum(),
            slow_never_correct_unsat_at100=(slow & (first==0) & ~match[:, -1]).sum(),
            median_first_correct_bp=np.median(first[late]),
            median_first_correct_gnn=np.median(gfirst[late]),
            repaired_bp_correct_before10=(r & (first>0) & (first<10)).sum(),
            repaired_bp_wrong_matches_only=(r & (first==0) & (first_match>0)).sum(),
            repaired_bp_never_matches=(r & (first_match==0)).sum(),
            repaired_and_bp100_success=(r & ~u).sum(),
            repaired_and_osd_success=(r & ~o).sum(),
            repaired_both_miss=unique.sum(),
            both_stronger_succeed_gnn_fails=(~u & ~o & g).sum(),
            new_failures_osd_fails=(loss & o).sum(),
            new_failures_both_stronger_succeed=(loss & ~o & ~u).sum(),
            repaired_gnn_correct_at100=(r & ~g100).sum(),
            repaired_gnn_stays_correct_10_to100=(r[ids] & gok[:, 9:].all(1)).sum(),
            new_failures_still_failed_gnn100=(loss & g100).sum(),
            bp_first_budget_meeting_gnn10_count=np.flatnonzero(plain_counts <= g.sum())[0]+1,
            gnn100_x_failures=(x100!=0).sum(), gnn100_z_failures=(z100!=0).sum(),
            gnn100_syndrome_mismatch=((z100>0)|(x100>0)).sum(),
            bp100_syndrome_mismatch=(~match[:, -1]).sum(),
            gnn100_wrong_class=(g100 & (z100<=0) & (x100<=0)).sum(),
            bp100_wrong_class=final_wrong.sum(),
            half_triples=(overlap & (weight==3)).sum(),
            half_triples_failed_gnn100=(overlap & (weight==3) & g100).sum()
        ))
        assert int(r.sum()) == int(late.sum() + (r & (first>0) & (first<10)).sum()
                                   + (r & (first==0)).sum())
        for j in ids:
            detailed.append(dict(
                p=p, seed=i, shot=int(j), effect="repair" if b[j] else "new_failure",
                bp10_z_class=label[j], z_weight=weight[j], sx_weight=syndrome_weight[j],
                first_match_bp=first_match[j], first_correct_bp=first[j], first_correct_gnn=gfirst[j],
                bp100_fail=int(u[j]), osd_fail=int(o[j]), gnn100_fail=int(g100[j]),
                gnn10_seeds_succeed=count[j]))
        # The gap is descriptive. It uses simulated true error locations and is
        # unavailable to the decoder. Errors equivalent modulo a stabilizer need
        # not agree on those locations.
        d = f[k+"_correction"].astype(float)
        chosen = f[k+"_ids"]
        e = z[chosen]
        gap = np.full(len(b), np.nan)
        gap[chosen] = (d*~e).sum(1)/(~e).sum(1) - (d*e).sum(1)/np.maximum(1, e.sum(1))
        assert (weight[hard]>0).all()
        for title, group in (("repaired", unique), ("unrepaired", hard & g)):
            for w in [None, *np.unique(weight[hard])]:
                m = group if w is None else group & (weight==w)
                if not m.any():
                    continue
                features.append(dict(
                    p=p, seed=i, group=title, z_weight_bin="all" if w is None else w,
                    n=m.sum(), mean_z_weight=weight[m].mean(), mean_sx_weight=syndrome_weight[m].mean(),
                    half_generator_overlap=(m & overlap).sum(),
                    mean_pairs_sharing_a_check=shared[m].mean(), mean_llr_gap=gap[m].mean(),
                    bp_ever_correct=(m & (first>0)).sum(), bp_wrong_matches_only=(m & (first==0) & (first_match>0)).sum(),
                    bp_never_matched=(m & (first_match==0)).sum()))
    for j in np.flatnonzero(hard):
        trajectories.append(dict(
            p=p, shot=j, z_weight=weight[j], x_syndrome_weight=syndrome_weight[j],
            half_generator_overlap=int(overlap[j]), shared_check_pairs=shared[j], bp10_z_class=label[j],
            first_match_bp=first_match[j], first_correct_bp=first[j], seeds_success=count[j],
            **{f"gnn10_s{i}_success": int(not g10[i,j]) for i in range(5)}))


if __name__ == "__main__":
    for name, rate in (("test_p04", .04), ("test_p06", .06)):
        analyze(name, rate)
    tests = sorted((r for r in comparisons if r["p_cc_mcnemar"] != ""), key=lambda r: r["p_cc_mcnemar"])
    assert len(tests) == 10
    adj = 0.
    for i, row in enumerate(tests):
        adj = min(1., max(adj, (len(tests)-i)*row["p_cc_mcnemar"]))
        row["p_holm_10"] = adj
    for row in comparisons:
        if row["p_holm_10"] != "":
            print(row)
    for file, table in [("comparisons", comparisons), ("repair_summary", summary), ("by_iteration", by_iter),
                        ("discordant_shots", detailed), ("both_miss", trajectories), ("structure", features)]:
        write(file+".csv", table)
