"""Tabulate a network prefix, then finish the five or seven layers on CPU."""
import ctypes as ct
import os,subprocess,time,json
import numpy as np
import torch
from fast import (HX, HERE, BUILD, ptr, edges, check_input, model_prior, make_table,
                  prefix_states, ordered_sum, update, messages)
from neural_screen import predict, load, P, Server, flags, write
from neural_speed import SEED, N, simulate
from lookup_depth import DEST
from lookup_bound import expansion
from cache72 import Cache

class Staged:
    @torch.no_grad()
    def __init__(self,net,p=P):
        assert len(net.mp_layers) in (5,7)
        BUILD.mkdir(exist_ok=True,parents=True)
        src=HERE/'stage5.cpp'
        lib=BUILD/('stage5.dll' if os.name=='nt' else 'stage5.so')
        if not lib.exists() or src.stat().st_mtime>lib.stat().st_mtime:
            opts=['-static-libgcc','-static-libstdc++'] if os.name=='nt' else ['-fPIC']
            subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-shared',*opts,str(src),'-o',str(lib)],check=True)
        self.dll=ct.CDLL(str(lib))
        self.dll.stage.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*10
        self.dll.stage.restype=ct.c_int
        self.net=net.cpu().eval()
        self.width=net.hidden_dim
        self.v,self.adj=edges(HX)
        self.neighbors=torch.as_tensor(self.adj//6,dtype=torch.long)
        self.data_neighbors=torch.as_tensor(self.v,dtype=torch.long)
        self.base,w,tr,v2,c2,v3=prefix_states(net,p)
        l3,l4=net.mp_layers[2:4]
        c3=update(l3,c2,ordered_sum(messages(l3,v2[w.flatten()],c2.repeat_interleave(6,0)).view(56,6,-1)))
        ix=expansion()
        self.compact=np.full(len(tr),-1,np.int32)
        self.compact[ix]=np.arange(len(ix))
        v3=v3[ix]
        v=v3.repeat_interleave(3,0)
        c=c3[tr[ix].flatten()]
        v4=update(l4,v3,ordered_sum(messages(l4,c,v).view(len(ix),3,-1)))
        m4=messages(l4,v,c)
        self.states=[t.contiguous().numpy() for t in (v4,c3,m4)]
        self.bytes=sum(a.nbytes for a in [self.compact,*self.states])
        self.args=[ptr(a) for a in (self.compact,*self.states)]

    @torch.no_grad()
    def batch(self,s):
        check_input(s)
        if s.max()>1:
            raise ValueError('expected binary syndrome')
        n=len(s)
        width=self.width
        v4=torch.empty((n*72,width))
        c3=torch.empty((n*36,width))
        agg=torch.empty_like(c3)
        code=self.dll.stage(n,width,ptr(self.v),ptr(self.adj),ptr(s),*self.args,
                            v4.data_ptr(),c3.data_ptr(),agg.data_ptr())
        if code:
            raise ValueError('inconsistent histogram key')
        l4,l5=self.net.mp_layers[3:5]
        c4=update(l4,c3,agg)
        def step(layer,src,dst,ids,degree):
            send=src.view(n,-1,width).index_select(1,ids).reshape(-1,width)
            recv=dst.repeat_interleave(degree,dim=0)
            m=messages(layer,send,recv).view(len(dst),degree,width)
            return update(layer,dst,ordered_sum(m))
        v5=step(l5,c4,v4,self.neighbors,3)
        if len(self.net.mp_layers)==7:
            l6,l7=self.net.mp_layers[5:7]
            c5=step(l5,v4,c4,self.data_neighbors,6)
            v6=step(l6,c5,v5,self.neighbors,3)
            c6=step(l6,v5,c5,self.data_neighbors,6)
            final=step(l7,c6,v6,self.neighbors,3)
        else:
            final=v5
        return (self.base+self.net.readout(final).reshape(n,72)).contiguous().numpy()

    def __call__(self,s):
        if len(s)<=256:
            return self.batch(s)
        return np.vstack([self.batch(s[j:j+256]) for j in range(0,len(s),256)])

@torch.no_grad()
def run():
    from fast import Native
    net=load('deep')
    s,z,x=simulate(P,N,SEED)
    # Regression check the three-layer code after factoring out prefix_states.
    small=load('A4')
    tab=make_table(small,P)
    assert np.max(np.abs(Native().lookup(s[:256],tab)-predict(small,s[:256],'cpu')))<1e-5
    stage=Staged(net)
    start=time.perf_counter()
    stage=Staged(net)
    setup=time.perf_counter()-start
    direct=predict(net,s,'cpu')
    values=stage(s)
    srv=Server(P,tab)
    ref=srv(s,10,values=direct)
    alt=srv(s,10,values=values)
    diff=float(np.abs(direct-values).max())
    print('staged',stage.bytes,setup,diff,flush=True)
    assert diff<.0001
    cache=Cache()
    cache.build(net,4)
    def combined(q):
        check_input(q)
        if q.max()>1:
            raise ValueError('expected binary syndrome')
        out=np.empty(q.shape,dtype='f')
        misses=np.empty(len(q),dtype='i')
        n=cache.dll.gather(len(q),ptr(cache.tab),ptr(cache.inverse),ptr(q),len(cache.keys),
                          ptr(cache.keys),ptr(cache.values),ptr(out),ptr(misses))
        if n:
            out[misses[:n]]=stage(q[misses[:n]])
        return out
    hybrid=combined(s)
    hybrid_out=srv(s,10,values=hybrid)
    result=dict(setup_s=setup,table_bytes=stage.bytes,shots=N,seed=SEED,
                direct_failures=int(flags(ref,z,x).sum()),max_prior_diff=diff,
                hard_diff=int((np.stack(ref)!=np.stack(alt)).any(axis=(0,2)).sum()),
                hybrid_max_diff=float(np.abs(hybrid-direct).max()),
                hybrid_hard_diff=int((np.stack(ref)!=np.stack(hybrid_out)).any(axis=(0,2)).sum()))
    print(result,flush=True)
    (DEST/'staged.json').write_text(json.dumps(result,indent=2)+'\n')
    times=[]
    rng=np.random.default_rng(94016)
    calls={'direct':lambda q:model_prior(net,q,P,True),'stage':stage,'hybrid':combined,
           'plain':lambda q:None}
    for b,n in [(1,401),(64,81)]:
        ids=rng.choice(N,(n+6,b),replace=False)
        for j,ix in enumerate(ids):
            q=s[ix]
            for method in rng.permutation(list(calls)):
                f=calls[method]
                start=time.perf_counter_ns()
                hats=srv(q,10,values=f(q))
                elapsed=(time.perf_counter_ns()-start)*1e-9
                if j>=6:
                    times.append(dict(batch=b,rep=j-6,method=method,seconds=elapsed))
    write(DEST/'stage_timing.csv',times)
    for b in (1,64):
        for method in calls:
            a=[r['seconds'] for r in times if r['batch']==b and r['method']==method]
            print(method,b,np.median(a),np.mean(a),np.quantile(a,.95))

if __name__=='__main__':
    run()
