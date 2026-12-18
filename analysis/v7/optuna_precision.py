"""Score the exact deployment path at each rate. Preserve neural GPU baselines."""
from optuna_cache import Hybrid
from optuna_confirm import E,SHOTS,RATES,read,folders,load,write,simulate,flags,summary,Server
import numpy as np
import torch
import time

def run():
    torch.set_num_threads(2)
    selections=read(E/'frozen.json')
    settings=selections['winner']
    rows=[]
    stats=[]
    rng=np.random.default_rng(98003)
    for r in RATES:
        p=r/100
        s,z,x=simulate(p,SHOTS,95000+r)
        study=np.load(E/f'outcomes_{r:02d}.npz')
        cached={}
        service=Server(p,np.zeros(30856,np.float32))
        for seed,folder in enumerate(folders(selections,'winner')):
            now=time.perf_counter()
            h=Hybrid(load(folder),settings['scale'],p)
            h.build(5)
            elapsed=time.perf_counter()-now
            values,n=h.lookup(s)
            for k,tag in [(10,'winner10'),(15,'winner'),(100,'winner100')]:
                key=tag+f'_s{seed}'
                f=flags(service(s,k,values=values),z,x)
                cached[key]=f
                reference=study[key]
                row=dict(rate=p,seed=seed,steps=k,model=tag,shots=SHOTS,hits=SHOTS-n,setup_s=elapsed,
                         cached_failures=int(f.sum()),study_failures=int(reference.sum()),
                         mismatches=int((f!=reference).sum()),repairs=int((~f&reference).sum()),
                         new_failures=int((f&~reference).sum()))
                rows.append(row)
            print('rate, seed, 100-step comparison',p,seed,rows[-1],flush=True)
            write(E/'precision.csv',rows)
        np.savez_compressed(E/f'cached_{r:02d}.npz',**cached)
        for k,tag in [(10,'winner10'),(15,'winner'),(100,'winner100')]:
            model=np.array([cached[tag+f'_s{i}'] for i in range(3)])
            reference=np.array([study[tag+f'_s{i}'] for i in range(3)])
            for name,ref in [('direct',reference),('BP'+str(k),study['BP'+str(k)][None,:]),
                             ('BP100',study['BP100'][None,:]),('OSD',study['OSD'][None,:])]:
                if name=='BP100' and k==100 and any(a['model']==tag and a['rate']==p and a['reference']==name for a in stats):
                    continue
                diff=ref.mean(0)-model.mean(0)
                vals,counts=np.unique(np.rint(3*diff).astype(int),return_counts=True)
                reps=rng.multinomial(SHOTS,counts/SHOTS,size=20000)
                lo,hi=np.quantile((reps@vals)*(100/(3*SHOTS)),[.025,.975])
                stats.append(dict(rate=p,model=tag,reference=name,steps=k,ler=model.mean(),
                                 sd=model.mean(1).std(ddof=1),ref_ler=ref.mean(),
                                 gain_pp=100*diff.mean(),lo_pp=lo,hi_pp=hi,relative_percent=100*diff.mean()/ref.mean()))
        write(E/'cached_summary.csv',stats)

if __name__=='__main__':
    run()
