"""Supplementary paired timings for the original full network and the empirical rule."""
from optuna_confirm import E, P, SHOTS, model_for, model_prior, write, simulate, flags, Server, fit, expansion, base_array
from time import perf_counter_ns
import torch
import numpy as np

@torch.no_grad()
def run():
    torch.set_num_threads(2)
    s,z,x=simulate(P,SHOTS,95004)
    saved=np.load(E/'outcomes_04.npz')
    tab=base_array(np.zeros(30856),P)
    tab[expansion()]=(float(tab[0])+.75*fit()['hist']).astype(np.float32)
    srv=Server(P,tab)
    assert np.array_equal(flags(srv(s,10,table=True),z,x),saved['frequency10'])
    rng=np.random.default_rng(98014)
    raw=[]
    for seed in range(3):
        net=model_for('V6_'+str(seed))
        def direct(q):
            if q.max()>1: raise ValueError('binary inputs required')
            return srv(q,10,values=model_prior(net,q,P,False),shared=True)
        def plain(q):
            if q.max()>1: raise ValueError('binary inputs required')
            return srv(q,10)
        assert np.array_equal(flags(direct(s[:256]),z[:256],x[:256]),saved[f'original_s{seed}'][:256])
        calls={'BP10':plain,'frequency10':lambda q:srv(q,10,table=True),'original':direct}
        for b,n in ((1,1001),(64,151)):
            picks=rng.choice(SHOTS,(n+10,b),replace=False)
            order=list(calls)
            for i,ix in enumerate(picks):
                q=s[ix]
                rng.shuffle(order)
                for name in order:
                    f=calls[name]
                    start=perf_counter_ns()
                    f(q)
                    elapsed=(perf_counter_ns()-start)*1e-9
                    if i>=10: raw.append(dict(seed=seed,batch=b,rep=i-10,model=name,seconds=elapsed))
    rows=[]
    for b in [1,64]:
        for name in calls:
            a=[r['seconds'] for r in raw if r['batch']==b and r['model']==name]
            m,u,v=np.percentile(a,[50,95,99])
            rows.append(dict(batch=b,model=name,n=len(a),median_s=m,mean_s=np.mean(a),p95_s=u,p99_s=v))
            print(rows[-1])
    write(E/'extra_timing.csv',rows)
    write(E/'extra_raw.csv',raw)

if __name__=='__main__':
    run()
