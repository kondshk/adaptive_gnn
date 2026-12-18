"""Exploratory six-step empirical control using the frozen ten-step frequency rule."""
from replication_engine import (CODES,R,E,P,SHOTS,SEEDS,Engine,matrices,read,load,verify,
                                samples,make_table,scale,torch)
from replication_timing import timed,aggregate
from replication_eval import classify,frequency
from replication_stats import write,pair,group
import numpy as np

def rank(h):
    a=h.copy()
    r=0
    for col in range(h.shape[1]):
        idx=np.flatnonzero(a[r:,col])
        if not len(idx):continue
        i=r+idx[0]
        a[[r,i]]=a[[i,r]]
        a[r+1:]^=a[r+1:,col,None]*a[r]
        r+=1
    return r

def verify_css(code):
    hx,hz,lx,lz=code
    n=hx.shape[1]
    assert n-rank(hx)-rank(hz)==12
    for a,b in [(hx,hz),(hx,lz),(hz,lx)]:
        assert not ((a@b.T)%2).any()
    assert rank((lx@lz.T)%2)==12

@torch.no_grad()
def run(n):
    folder=R/CODES[n]
    if (folder/'control_time.csv').exists():
        raise FileExistsError('refusing to replace a completed run')
    code=matrices(n)
    verify_css(code)
    eng=Engine(code)
    s,z,x=samples(code,SHOTS,read(folder/'data.json')['generator'])
    d=dict(np.load(folder/'masks.npz'))
    rule=frequency()
    rng=np.random.default_rng(110000+n)
    raw=[]
    out={}
    records=[]
    for early in (False,True):
        p='early' if early else 'fixed'
        name=p+'_freq_6'
        m,l=classify(code,eng.run(s,6,early,lut=rule)[0],z,x)
        out[name]=m|l
        out[name+'_mismatch']=m
        for model in ['fast_6','BP_6','BP_10']:
            tag=p+'_'+model
            values=np.stack([d[k] for k in group(d,tag)])
            row=pair(values,out[name][None,:],rng)
            records.append(dict(code=n,model=tag,ref=name,**row))
            if model=='fast_6':
                print(n,tag,row,flush=True)
    for seed in SEEDS:
        lut=scale(make_table(load(verify('fast',seed)),P),read(E/'frozen.json')['fast']['scale'],P)
        calls={'early_fast_6':lambda q:eng.run(q,6,True,lut=lut)[0],
               'early_freq_6':lambda q:eng.run(q,6,True,lut=rule)[0],
               'early_BP_10':lambda q:eng.run(q,10,True)[0]}
        # Independent timing schedule, disjoint RNG seed from the main timings.
        timed(calls,s,seed,raw,small=True,offset=500000)
    np.savez_compressed(folder/'control.npz',**out)
    write(folder/'control.csv',records)
    aggregate(raw,folder,'control_time')

if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    for n in ([int(a) for a in sys.argv[1:]] or CODES):run(n)
