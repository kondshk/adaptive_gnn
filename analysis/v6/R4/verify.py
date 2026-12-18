"""Compare the two-arm calculation with the original three-arm code and historical file."""
from followup import paired, PLAN, paper, np, repo, json, root, path, read
import time

def check():
    t=time.perf_counter()
    ref=repo/'results/tables_v2'
    cells=json.loads((ref/'oracle_mean.json').read_text())['cells']
    old=np.load(ref/'oracle_mean_failures.npz')
    records=[]
    for name,(first,_) in PLAN.items():
        key=name+'_p0.04_s1.0'
        historic=cells[key]
        s=historic['data_seeds'][0]
        size=historic['mean']['shots']//len(historic['data_seeds'])
        v=paired(name,s,size)
        for pos,k in enumerate(['mean','oracle']):
            assert np.array_equal(v[pos],old[key+'_'+k][:size]),(name,k)
        print(name,'historical paired shots reproduced:',size,flush=True)
        for seed in (first,first+13):
            control=paper._oracle_chunk((name,.04,1.,2500,seed,'mean'))
            a=read(name,seed) if path(name,seed).exists() else paired(name,seed,2500)
            for pos,k in enumerate(['mean','oracle']):
                assert np.array_equal(a[pos],control[k]),(name,seed,k)
            np.save(root/f'check_{seed}.npy',np.stack([control['mean'],control['oracle']]),allow_pickle=False)
            records.append(dict(code=name,seed=seed,shots=2500,historical_seed=s,historical_shots=size))
        print(name,'two fresh blocks match audit_tables_v2._oracle_chunk',flush=True)
    (root/'checks.json').write_text(json.dumps(records,indent=2)+'\n')
    print('All checks passed in',round(time.perf_counter()-t,1),'seconds.')
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Use assertions')
    check()
