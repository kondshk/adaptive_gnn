"""Timing pilot on independent data. No changes to the paper's stored outputs."""
from pathlib import Path
import os, sys, time, json, platform
from importlib.metadata import version
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor

for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
sys.dont_write_bytecode=True
repo = Path(__file__).resolve().parents[3]
here = Path(os.environ.get("V6_RESULTS", repo / "runs/v6")) / "R4"
here.mkdir(parents=True, exist_ok=True)
pilot = repo / "results/v6/R4/pilot_10.json"
sys.path.insert(0,str(repo))
import numpy as np
import audit_tables_v2 as paper

def run(args):
    result=paper._oracle_chunk(args)
    return {key:result[key] for key in ('mean','oracle')}

if __name__=='__main__':
    w=int(sys.argv[1]) if len(sys.argv)>1 else 10
    start=time.perf_counter()
    records=[]
    arrays={}
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('spawn')) as pool:
        for idx,code in enumerate(['288_12_18','288_12_18','288_12_18','144_12_12','72_12_6']):
            n=1000
            seeds=[31000000+w*10000+idx*100+i for i in range(w)]
            args=[(code,.04,1.,n,seed,'mean') for seed in seeds]
            t=time.perf_counter()
            blocks=list(pool.map(run,args))
            a,b=[np.concatenate([r[k] for r in blocks]) for k in ('mean','oracle')]
            seconds=time.perf_counter()-t
            assert a.dtype==b.dtype==bool and len(a)==len(b)==w*n
            arrays[str(idx)+'_mean']=a
            arrays[str(idx)+'_oracle']=b
            rec=dict(code=code,shots=len(a),seeds=seeds,seconds=seconds,shots_per_second=len(a)/seconds,
                     mean_fail=int(a.sum()),oracle_fail=int(b.sum()),cold=(idx==0))
            print(rec,flush=True)
            records.append(rec)
    total=time.perf_counter()-start
    print('wall time incl pool',total,flush=True)
    np.savez_compressed(here/f'pilot_{w}.npz',**arrays)
    summary=dict(p=.04,sigma=1.,eta=paper.ETA,anchor='mean',workers=w,shots_per_seed=n,python=platform.python_version(),
                 packages={k:version(k) for k in ['numpy','scipy','ldpc']},wall_seconds=total,records=records)
    (here/f'pilot_{w}.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
