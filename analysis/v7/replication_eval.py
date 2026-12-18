"""Fresh paired replication on three code sizes. No fitting or model selection."""
import time,json,argparse
import numpy as np
from replication_engine import (R,verify,SEEDS,P,SHOTS,CODES,Engine,matrices,samples,serial_pair,osd,
                                graph_prior,make_table,read,load,E,write,torch)
from optuna_confirm import scale,init,fit,expansion,base_array

def classify(code,hats,z,x):
    m=np.zeros(len(z),bool)
    f=m.copy()
    for h,l,a,b in [(code[0],code[2],hats[0],z),(code[1],code[3],hats[1],x)]:
        residual=a^b
        active=np.flatnonzero(residual.any(1))
        r=residual[active]
        m[active]|=((r@h.T)%2).any(1)
        f[active]|=((r@l.T)%2).any(1)
    return m,f&~m

def frequency():
    tab=base_array(np.zeros(30856),P)
    tab[expansion()]=(float(tab[0])+.75*fit()['hist']).astype('f')
    return tab

def evaluate(n,pilot=False):
    target=R/CODES[n]
    target.mkdir(exist_ok=True,parents=True)
    count=512 if pilot else SHOTS
    out=target/('pilot.json' if pilot else 'masks.npz')
    if not pilot and out.exists():
        raise FileExistsError(out)
    seed=(104500 if pilot else 105000)+n
    code=matrices(n)
    engine=Engine(code)
    start=time.perf_counter()
    s,z,x=samples(code,count,seed)
    rows=[]
    masks={}
    work={}
    def record(name,hats,used=None):
        bad,logical=classify(code,hats,z,x)
        ref=engine.report(tuple(a[:256] for a in hats),z[:256],x[:256])
        assert np.array_equal(ref.syndrome_mismatch,bad[:256]) and np.array_equal(ref.logical_flip,logical[:256])
        assert name not in masks
        masks[name]=bad|logical
        masks[name+'_mismatch']=bad
        row=dict(model=name,shots=count,failures=int((bad|logical).sum()),mismatch=int(bad.sum()),
                 logical_only=int(logical.sum()),mean_z='',mean_x='')
        if used is not None:
            work[name]=used.astype('uint8')
            row.update(mean_z=used[0].mean(),mean_x=used[1].mean())
        rows.append(row)
    def decode(tag,steps,lut=None,v=None):
        for early in (False,True):
            policy='early' if early else 'fixed'
            for k in steps:
                hats,it=engine.run(s,k,early,lut=lut,v=v)
                if early:
                    assert (it>=0).all() and (it<=k).all()
                record(f'{policy}_{tag}_{k}',hats,it)
    baseline_start=time.perf_counter()
    record('OSD',osd(serial_pair(code),s))
    decode('BP',[6,10,15,24,100])
    decode('freq',[10],lut=frequency())
    baseline=time.perf_counter()-baseline_start
    print('baselines',n,baseline,flush=True)
    info=read(E/'frozen.json')
    tests=[]
    for j in ([0] if pilot else SEEDS):
        t=time.perf_counter()
        fast=load(verify('fast',j))
        lut=scale(make_table(fast,P),info['fast']['scale'],P)
        # Verify all compact learned priors against a direct independent forward pass.
        a=engine.lookup(s,lut)
        b=scale(graph_prior(fast,code[0],s),info['fast']['scale'],P)
        disagreement=float(np.abs(a-b).max())
        assert disagreement<1e-4
        for early in (False,True):
            hv,_=engine.run(s,6,early,v=b)
            ht,_=engine.run(s,6,early,lut=lut)
            tests.append(dict(seed=j,early=early,max_prior_diff=disagreement,
                              vectors_different=int((np.stack(hv)!=np.stack(ht)).any(axis=(0,2)).sum())))
        decode(f'fast{j}',[6,10],lut=lut)
        deep=load(verify('winner',j))
        v=scale(graph_prior(deep,code[0],s),info['winner']['scale'],P)
        assert np.isfinite(v).all()
        decode(f'deep{j}',[10,15,100],v=v)
        one=time.perf_counter()-t
        print('seed',n,j,round(one,2),'s',flush=True)
    elapsed=time.perf_counter()-start
    if pilot:
        out.write_text(json.dumps(dict(generator=seed,count=count,seconds=elapsed,
                                       estimate_s=(elapsed+4*one)*SHOTS/count),indent=2))
        return
    np.savez_compressed(target/'iterations.npz',**work)
    write(target/'counts.csv',rows)
    write(target/'agreement.csv',tests)
    (target/'data.json').write_text(json.dumps(dict(code=CODES[n],generator=seed,shots=count,p=P,bias=20,
                training_seeds=list(SEEDS),seconds=elapsed),indent=2)+'\n')
    np.savez_compressed(out,**masks)
    print('complete',n,round(elapsed,2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--lengths',nargs='+',type=int,choices=list(CODES),default=list(CODES))
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    init()
    if not args.pilot:
        for label in ('fast','winner'):
            for seed in SEEDS:
                verify(label,seed)
    for n in args.lengths:
        evaluate(n,args.pilot)
