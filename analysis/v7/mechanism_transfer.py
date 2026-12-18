"""Exploratory paired diagnostics on the replication inputs, without refitting."""
import numpy as np
from replication_engine import CODES, R, Engine, matrices, samples, read
from replication_stats import write

def check(n):
    folder=R/CODES[n]
    data=read(folder/'data.json')
    code=matrices(n)
    s,z,x=samples(code,data['shots'],data['generator'])
    bad=dict(np.load(folder/'masks.npz'))
    engine=Engine(code)
    # The stored count at the cap includes both matches and failures.
    (hz,hx),steps=engine.run(s,100,True)
    np.testing.assert_array_equal(steps,np.load(folder/'iterations.npz')['early_BP_100'])
    np.testing.assert_array_equal(engine.report((hz,hx),z,x).failure,bad['early_BP_100'])
    matched=~(((hz^z)@code[0].T)%2).any(axis=1)
    late=(steps[0]>10)&matched
    triples=(z.sum(1)==3)&((z@code[1].T)==3).any(axis=1)
    base=bad['fixed_BP_10']
    rows=[]
    for model in ['fixed_BP_10','fixed_BP_100','OSD']+[f'fixed_deep{i}_10' for i in range(5)]:
        repair=base&~bad[model]
        rows.append(dict(model=model,shots=len(s),repairs=repair.sum(),late_repairs=(repair&late).sum(),
                         late_baseline=(base&late).sum(),triples=triples.sum(),
                         failed_triples=(bad[model]&triples).sum()))
    write(folder/'mechanism.csv',rows)
    print(n,[(r['model'],int(r['repairs']),int(r['late_repairs']),int(r['triples']),int(r['failed_triples'])) for r in rows])

if __name__=='__main__':
    for length in CODES:
        check(length)
