"""Descriptive tests of an exact fixed shift in the flooding-BP iteration count."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/v7'
SRC = ROOT / 'results/v6/R1'


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/name).open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def analyze():
    pairs, matching, curves = [], [], []
    for rate in (4,6):
        split = f'test_p{rate:02d}'
        f = np.load(SRC / (split+'_traces.npz'))
        eq = np.load(SRC / (split+'_equal_budget.npz'))
        bp = (f['bp_z'] != 0) | (f['bp_x'] != 0)
        g = np.array([eq[f's{i}_counts'] for i in range(5)])
        n = len(bp)
        b = bp.sum(0)
        assert np.array_equal(bp[:,9],f['bp10']) and np.array_equal(bp[:,-1],f['bp100'])
        mean = g.mean(0)
        ever_correct = (~bp).any(axis=1)
        flags = np.array([f[f'gnn_bp10_s{i}'] for i in range(5)])
        assert np.array_equal(flags.sum(1), g[:,9])
        common = (~ever_correct & ~flags.any(0)).sum()
        print('Rate',rate,'n',n,'Never correct',(~ever_correct).sum(),'all five rescue',common)
        for j in range(100):
            idx = np.flatnonzero(b <= mean[j])
            first = int(idx[0]+1) if len(idx) else None
            matching.append(dict(p=rate/100,gnn_steps=j+1,bp_first=first,
                                 extra=first-j-1 if first else None))
            curves.append(dict(p=rate/100,shots=n,iteration=j+1,bp=b[j],gnn_mean=mean[j],
                               gnn_lo=g[:,j].min(),gnn_hi=g[:,j].max(),osd100=f['bposd'].sum()))
            if j+1 in (5,10,15,20,50,90,100):
                print('G',j+1,mean[j],'BP',first)
        for seed,fail in enumerate(flags):
            # Include every later BP decision, even if BP left and returned to a solution.
            wins = ((~fail)[:,None] & bp).sum(0)
            losses = (fail[:,None] & ~bp).sum(0)
            assert np.array_equal(wins-losses, b-fail.sum())
            rec = dict(p=rate/100, seed=seed, shots=n, gnn10=fail.sum(),
                       repairs=wins[9], new_failures=losses[9],
                       never_correct_repairs=(~ever_correct & ~fail).sum(),
                       all_seeds_never_correct_repairs=common,
                       min_disagreements_from_10=(wins+losses)[9:].min(),
                       closest_step=10+(wins+losses)[9:].argmin())
            for t in (15,24 if rate==4 else 23,100):
                label = 'matched' if t in (23,24) else str(t)
                rec['step_'+label] = t
                rec['bp_'+label] = b[t-1]
                rec['wins_'+label] = wins[t-1]
                rec['losses_'+label] = losses[t-1]
            print(seed,'never',rec['never_correct_repairs'],'min disagreements',
                  rec['min_disagreements_from_10'],'vs BP15',b[14],
                  'matched wins/losses',rec['wins_matched'],rec['losses_matched'])
            pairs.append(rec)
    save('shift_pairs.csv',pairs)
    save('shift_crossings.csv',matching)
    save('iteration_curves.csv',curves)


if __name__=='__main__':
    analyze()
