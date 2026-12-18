"""Repeated paired timing of both final implementations and fixed-step BP.
Timing across seeds on the 4% confirmation sample, without further tuning.
"""
from optuna_cache import Hybrid
from optuna_confirm import E,D,read,folders,load,P,SHOTS,scale,write,store
from fast import simulate,make_table,flags,serial,decode_serial,model_prior,model_for
from neural_screen import Server
from benchmark import hardware
import time
import numpy as np
import torch

@torch.no_grad()
def run():
    torch.set_num_threads(2)
    frozen=read(E/'frozen.json')
    w=frozen['winner']
    opt=frozen['fast']
    s,z,x=simulate(P,SHOTS,95004)
    saved=np.load(E/'outcomes_04.npz')
    assert int(w['steps'])==15 and opt['steps']==6
    ids=np.random.default_rng(97032)
    raw=[]
    stats=[]
    checks=[]
    for seed,(wd,fd) in enumerate(zip(folders(frozen,'winner'),folders(frozen,'fast'))):
        net=load(wd)
        t=time.perf_counter()
        h=Hybrid(net,w['scale'])
        info=h.build(5)
        info['setup_s']=time.perf_counter()-t
        info['seed']=seed
        tab=make_table(load(fd),P)
        srv=Server(P,scale(tab,opt['scale'],P))
        v,miss=h.lookup(s)
        info['hits']=len(s)-miss
        values=np.vstack([model_prior(net,s[j:j+256],P,True) for j in range(0,len(s),256)])
        values=scale(values,w['scale'],P)
        info['max_abs_diff']=float(np.abs(v-values).max())
        assert info['max_abs_diff']<1e-4
        for k,name in [(10,'winner10'),(15,'winner'),(100,'winner100')]:
            direct=srv(s,k,values=values)
            via=srv(s,k,values=v)
            info[f'hard_diff_{k}']=int((np.stack(direct)!=np.stack(via)).any(axis=(0,2)).sum())
            info[f'flag_diff_{k}']=int((flags(via,z,x)!=saved[f'{name}_s{seed}']).sum())
        assert np.array_equal(flags(srv(s,6,table=True),z,x),saved[f'fast_s{seed}'])
        checks.append(info)
        write(E/'replay_agreement.csv',checks)
        print('checked',seed,info,flush=True)
        def plain(q,k):
            if q.max()>1:
                raise ValueError('binary required')
            return srv(q,k)
        calls={}
        for steps in (6,10,15,24,100):
            calls[f'BP{steps}']=lambda q,k=steps:plain(q,k)
        for steps,name in [(10,'winner10'),(15,'winner'),(100,'winner100')]:
            calls[name]=lambda q,k=steps:srv(q,k,values=h.lookup(q)[0])
        calls['fast']=lambda q:srv(q,6,table=True)
        pair=serial(float(np.float32(P)),100)
        calls['OSD']=lambda q:decode_serial(pair,q)
        # Check all variants on one fresh batch before timing.
        sample=s[:64]
        for name,fun in calls.items():
            key=name+f'_s{seed}' if name.startswith('winner') or name=='fast' else name
            assert np.array_equal(flags(fun(sample),z[:64],x[:64]),saved[key][:64])
        for b,count in [(1,1001),(64,151)]:
            order=list(calls)
            picks=ids.choice(len(s),(count+10,b),replace=False)
            for i,ix in enumerate(picks):
                q=s[ix]
                ids.shuffle(order)
                for name in order:
                    f=calls[name]
                    t=time.perf_counter_ns()
                    f(q)
                    elapsed=(time.perf_counter_ns()-t)*1e-9
                    if i>=10:
                        raw.append(dict(seed=seed,batch=b,rep=i-10,model=name,seconds=elapsed))
            for name in calls:
                a=[r['seconds'] for r in raw if r['model']==name and r['batch']==b and r['seed']==seed]
                m,u,v99=np.percentile(a,[50,95,99])
                stats.append(dict(seed=seed,batch=b,model=name,n=count,median_s=m,mean_s=np.mean(a),p95_s=u,p99_s=v99))
        print('timed',seed,flush=True)
        write(E/'replay_raw.csv',raw)
        write(E/'replay_by_seed.csv',stats)
    pooled=[]
    for b in (1,64):
        for name in calls:
            a=[r['seconds'] for r in raw if r['batch']==b and r['model']==name]
            med,hi,tail=np.percentile(a,[50,95,99])
            pooled.append(dict(batch=b,model=name,n=len(a),median_s=med,mean_s=np.mean(a),p95_s=hi,p99_s=tail))
    write(E/'replay_timing.csv',pooled)
    store(E/'replay_meta.json',dict(**hardware(),rng=97032,training_seeds=[0,1,2],p=P,shot_seed=95004))

if __name__=='__main__':
    run()
