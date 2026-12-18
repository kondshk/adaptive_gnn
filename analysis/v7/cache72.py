"""Fixed-prior cache for five or more layers on the 6 by 6 BB graph.

Canonicalize under 36 translations and an axis swap with block exchange.
Keys come from the code only, priors from the frozen network only.
"""
import ctypes as ct
from itertools import combinations
from math import comb
import os,subprocess,time,json
import numpy as np
import torch
from fast import HX, HERE, BUILD, ptr, check_input, model_prior
from neural_screen import predict, load, P, Server, flags, write
from neural_speed import SEED, N, simulate
from lookup_depth import DEST,rank

def permutations():
    x=np.arange(36).reshape(6,6)
    h=HX.astype('uint8')
    rows=[]
    vs=[]
    for flip in [False,True]:
        for i in range(6):
            for j in range(6):
                r=np.roll(x.T if flip else x,(i,j),(0,1)).ravel()
                v=np.r_[r+36,r] if flip else np.r_[r,r+36]
                assert np.array_equal(h[r][:,v],h)
                rows.append(r)
                vs.append(v)
    rows=np.array(rows)
    # The all-zero vertex can be sent to every data position.
    assert len(np.unique(np.asarray(vs)[:,0]))==72
    return rows,np.array(vs)

class Cache:
    def __init__(self):
        BUILD.mkdir(exist_ok=True,parents=True)
        src=HERE/'cache72.cpp'
        lib=BUILD/('cache72.dll' if os.name=='nt' else 'cache72.so')
        if not lib.exists() or src.stat().st_mtime>lib.stat().st_mtime:
            opts=['-static-libgcc','-static-libstdc++'] if os.name=='nt' else ['-fPIC']
            subprocess.run(['g++','-O3','-march=native','-shared',*opts,str(src),'-o',str(lib)],check=True)
        self.dll=ct.CDLL(str(lib))
        t=ct.c_void_p
        self.dll.normalize.argtypes=[ct.c_int,t,t,t]
        self.dll.normalize.restype=None
        self.dll.gather.argtypes=[ct.c_int,t,t,t,ct.c_int,t,t,t,t]
        self.dll.gather.restype=ct.c_int
        rows,v=permutations()
        self.inverse=np.ascontiguousarray(np.argsort(v,axis=1),dtype='uint8')
        self.bits=np.uint64(1)<<np.arange(36,dtype='uint64')
        self.col=self.bits@HX.astype('uint64')
        lut=self.bits[np.argsort(rows,axis=1)].T.reshape(4,9,72)
        binary=(np.arange(512)[:,None]>>np.arange(9))&1
        self.tab=np.ascontiguousarray(binary.astype('uint64')@lut)
        self.hits=None
        # Burnside's lemma on the image of H_X.
        h=HX.astype('uint8')
        fixed=[1<<(rank(h)-rank(h^h[r])) for r in rows]
        assert sum(fixed)%72==0
        self.orbits=sum(fixed)//72

    def normalize(self,words):
        w=np.ascontiguousarray(words,dtype='uint64')
        out=np.empty_like(w)
        self.dll.normalize(w.size,ptr(self.tab),ptr(w),ptr(out))
        return out

    def low_weight_keys(self,w):
        # Translation and block swap let us fix one error at vertex zero.
        keys=[np.zeros(1,dtype='uint64'),self.col[:1]]
        for wt in range(2,w+1):
            ix=np.fromiter((i for t in combinations(range(1,72),wt-1) for i in t),dtype=np.uint8,
                            count=comb(71,wt-1)*(wt-1)).reshape(-1,wt-1)
            keys.append(np.bitwise_xor.reduce(self.col[ix],axis=1)^self.col[0])
        return np.unique(self.normalize(np.concatenate(keys)))

    def build(self,net,w=4):
        self.net=net.cpu().eval()
        self.keys=self.low_weight_keys(w)
        raw=np.zeros((len(self.keys),72),dtype='uint8')
        raw[:,:36]=(self.keys[:,None]&self.bits)!=0
        self.values=predict(self.net,raw,'cpu')
        assert self.values.shape==(len(raw),72) and self.values.dtype==np.float32
        assert self.values.flags.c_contiguous

    @torch.no_grad()
    def lookup(self,s):
        check_input(s)
        if s.max()>1:
            raise ValueError('expected binary syndrome')
        out=np.empty(s.shape,dtype='f')
        ids=np.empty(len(s),dtype='i')
        n=self.dll.gather(len(s),ptr(self.tab),ptr(self.inverse),ptr(s),len(self.keys),ptr(self.keys),
                          ptr(self.values),ptr(out),ptr(ids))
        if n:
            out[ids[:n]]=predict(self.net,s[ids[:n]],'cpu')
        return out,ids[:n]

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    net=load('deep')
    cache=Cache()
    s,z,x=simulate(P,N,SEED)
    canonical=cache.normalize(s[:,:36].astype('uint64')@cache.bits)
    rows=[]
    for w in [2,3,4,5]:
        keys=cache.low_weight_keys(w)
        rows.append(dict(max_weight=w,unique_keys=len(keys),hits=int(np.isin(canonical,keys).sum()),
                         shots=len(s),value_bytes=288*len(keys),key_bytes=8*len(keys)))
    print(rows,flush=True)
    write(DEST/'coverage.csv',rows)
    start=time.perf_counter()
    cache.build(net,4)
    seconds=time.perf_counter()-start
    print('built',len(cache.keys),'in',seconds,flush=True)
    direct=predict(net,s,'cpu')
    approx,miss=cache.lookup(s)
    assert np.array_equal(np.flatnonzero(~np.isin(canonical,cache.keys)),miss)
    service=Server(P,np.zeros(30856,np.float32))
    ref=service(s,10,values=direct)
    other=service(s,10,values=approx)
    err=np.abs(direct-approx)
    assert err.max()<1e-4
    results=dict(full_orbits=cache.orbits,canonical_full_value_bytes=cache.orbits*288,
                 transform_bytes=cache.tab.nbytes+cache.inverse.nbytes,setup_s=seconds,
                 development_seed=SEED,shots=N,hits=N-len(miss),max_prior_diff=float(err.max()),
                 direct_failures=int(flags(ref,z,x).sum()),cache_failures=int(flags(other,z,x).sum()),
                 hard_vector_diff=int((np.stack(ref)!=np.stack(other)).any(axis=(0,2)).sum()),
                 flags_diff=int((flags(ref,z,x)!=flags(other,z,x)).sum()))
    print(results,flush=True)
    (DEST/'cache.json').write_text(json.dumps(results,indent=2)+'\n')
    rng=np.random.default_rng(94015)
    latency=[]
    with torch.no_grad():
        for b,n in [(1,401),(64,81)]:
            ids=rng.choice(N,(n+6,b),replace=False)
            for j,idx in enumerate(ids):
                batch=s[idx]
                for use in rng.permutation([True,False]):
                    start=time.perf_counter_ns()
                    if use:
                        v,miss=cache.lookup(batch)
                    else:
                        v=model_prior(net,batch,P,True)
                    h=service(batch,10,values=v)
                    seconds=(time.perf_counter_ns()-start)*1e-9
                    if j>=6:
                        latency.append(dict(batch=b,rep=j-6,method='cache' if use else 'direct',
                                            misses=len(miss) if use else '',seconds=seconds))
    write(DEST/'cache_timing.csv',latency)
    for b in (1,64):
        for name in ('cache','direct'):
            a=[r['seconds'] for r in latency if r['method']==name and r['batch']==b]
            print(name,b,np.median(a),np.mean(a),np.quantile(a,.95))

if __name__=='__main__':
    main()
