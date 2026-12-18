"""Absolute LER and paired differences for frozen checkpoints on unused streams."""
from pathlib import Path
import numpy as np
import csv
import math

DEST=Path(__file__).resolve().parents[2]/'results/v7/phase_bc'
LABELS=['BP10','BP24','BP100','OSD','V6_10','V6_100','A0','A1','A4','LUT']
PAIRS=[('V6_10','BP10'),('V6_100','BP100'),('V6_10','BP24'),('A0','BP10'),('A1','BP10'),
       ('A4','BP10'),('A1','A0'),('A4','A1'),('A4','A0'),('A4','BP24'),('A4','BP100'),
       ('A4','OSD'),('LUT','A4'),('V6_100','OSD'),('V6_10','OSD')]


def save(name,rows):
    with (DEST/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def interval(values,rng):
    # Bootstrap each paired shot as a single unit. Multinomial sampling on the
    # discrete support gives the same law as resampling all rows explicitly.
    levels,counts=np.unique(values,return_counts=True)
    size=len(values)
    draws=rng.multinomial(size,counts/size,size=20000)
    means=(draws*levels).sum(1)/size
    return np.percentile(means,[2.5,97.5])


def wilson(rate,n):
    z=1.959963984540054
    c=(rate+z*z/(2*n))/(1+z*z/n)
    r=z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
    return c-r,c+r


def run():
    absolute,paired=[],[]
    rng=np.random.default_rng(71501)
    with (DEST/'fresh.csv').open() as f:
        stats=list(csv.DictReader(f))
    assert len(stats)==8
    for i,row in enumerate(stats,1):
        n,p=int(row['n']),float(row['p'])
        assert n==20000 and int(row['seed'])==77000+i and p==i/100
        with np.load(DEST/f'fresh_{i:02d}.npz') as d:
            flags={key:d[key] for key in d.files}
        assert len(flags)==20
        for key,val in flags.items():
            assert val.dtype==bool and val.shape==(n,) and val.sum()==int(row[key])
        assert int(row['block_flag_diff'])==(flags['A4']!=flags['LUT']).sum()
        assert not ((flags['A0']!=flags['A1']) & (flags['base_x']==flags['shared_x'])).any()
        rates={}
        for name in LABELS:
            if name.startswith('V6'):
                steps=name.split('_')[1]
                matrix=np.stack([flags[f'V6_{j}_{steps}'] for j in range(5)])
                r=matrix.mean(0)
                sd=matrix.mean(1).std(ddof=1)
                few=int(matrix.sum(1).min())
                ci=interval(r,rng)
                method='paired-shot bootstrap'
            else:
                r=flags[name].astype(float)
                sd=''
                few=int(r.sum())
                ci=wilson(r.mean(),n)
                method='Wilson'
            rates[name]=r
            absolute.append(dict(p=p,model=name,shots=n,mean_failures=round(r.sum(),2),
                                 ler=r.mean(),lower=ci[0],upper=ci[1],method=method,seed_sd=sd,
                                 min_events=few,preliminary=few<100))
        for model,ref in PAIRS:
            d=rates[ref]-rates[model]
            w=np.maximum(d,0).sum()
            l=np.maximum(-d,0).sum()
            lo,hi=interval(d,rng)
            # At zero discordances, the empirical bootstrap cannot estimate
            # unobserved variation. Report no interval instead of a zero-width CI.
            estimable=(w+l)>=10
            paired.append(dict(p=p,model=model,reference=ref,wins=round(w,2),losses=round(l,2),
                               gain_pp=d.mean()*100,lower_pp=lo*100 if estimable else '',
                               upper_pp=hi*100 if estimable else '',
                               relative_pct=100*d.mean()/rates[ref].mean()))
    save('absolute.csv',absolute)
    save('paired.csv',paired)
    print('Verified 160,000 paired shots, 8 rates and 20 outcome vectors per rate.')


if __name__=='__main__':
    run()
