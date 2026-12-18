"""Post-selection CPU replay of the best deep trial at p=0.04."""
from optuna_confirm import E,D,read,P,SHOTS,scale,load
from fast import simulate,check_input,ptr,model_prior,flags
from neural_screen import Server,write
from stage5 import Staged
from cache72 import Cache
import json,time
import numpy as np
import torch

class Hybrid:
    def __init__(self,net,g,p=P):
        self.g=g
        self.p=p
        self.net=net
        self.stage=Staged(net,p)
        self.cache=Cache()

    def build(self,weight):
        t=time.perf_counter()
        c=self.cache
        c.keys=c.low_weight_keys(weight)
        raw=np.zeros((len(c.keys),72),dtype='uint8')
        raw[:,:36]=(c.keys[:,None]&c.bits)!=0
        c.values=scale(self.stage(raw),self.g,self.p)
        assert c.values.dtype==np.float32 and c.values.flags.c_contiguous
        return dict(weight=weight,entries=len(c.keys),value_bytes=c.values.nbytes,
                    index_bytes=c.keys.nbytes+c.tab.nbytes+c.inverse.nbytes,
                    staged_bytes=self.stage.bytes,build_s=time.perf_counter()-t)

    def lookup(self,s):
        check_input(s)
        if s.max()>1:
            raise ValueError('binary syndrome expected')
        c=self.cache
        out=np.empty(s.shape,dtype='f')
        ids=np.empty(len(s),dtype='i')
        n=c.dll.gather(len(s),ptr(c.tab),ptr(c.inverse),ptr(s),len(c.keys),
                       ptr(c.keys),ptr(c.values),ptr(out),ptr(ids))
        if n:
            out[ids[:n]]=scale(self.stage(s[ids[:n]]),self.g,self.p)
        return out,n

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    targets=read(E/'frozen.json')
    name='winner' if targets['winner']['depth']>3 else min(['depth5','depth7'],key=lambda a:targets[a]['failures'])
    row=targets[name]
    net=load(D/row['trial'])
    k,g=row['steps'],row['scale']
    s,z,x=simulate(P,SHOTS,95004)
    service=Server(P,np.zeros(30856,np.float32))
    t=time.perf_counter()
    hybrid=Hybrid(net,g)
    setup=time.perf_counter()-t
    print('Start hybrid CPU replay',row,flush=True)
    info=hybrid.build(5)
    info.update(trial=row['trial'],label=name,steps=k,scale=g,stage_setup_s=setup,shots=SHOTS)
    v,n=hybrid.lookup(s)
    ref=np.vstack([model_prior(net,s[i:i+256],P,True) for i in range(0,len(s),256)])
    values=scale(ref,g,P)
    h1=service(s,k,values=values)
    h2=service(s,k,values=v)
    saved=np.load(E/'outcomes_04.npz')[name+'_s0']
    info.update(hits=SHOTS-n,max_abs_diff=float(np.max(np.abs(values-v))),
                hard_diff=int((np.stack(h1)!=np.stack(h2)).any(axis=(0,2)).sum()),
                hybrid_failures=int(flags(h2,z,x).sum()),direct_failures=int(flags(h1,z,x).sum()),
                different_from_study=int((flags(h2,z,x)!=saved).sum()))
    print(info,flush=True)
    assert info['max_abs_diff']<1e-4
    (E/'cache_info.json').write_text(json.dumps(info,indent=2)+'\n')
    def direct(q):
        check_input(q)
        if q.max()>1:
            raise ValueError('binary syndrome expected')
        return scale(model_prior(net,q,P,True),g,P)
    def plain(q):
        check_input(q)
        if q.max()>1:
            raise ValueError('binary syndrome expected')
        return None
    calls={'hybrid':lambda q:hybrid.lookup(q)[0],'direct':direct,
           'staged':lambda q:scale(hybrid.stage(q),g,P),'BP':plain}
    rng=np.random.default_rng(97015)
    raw=[]
    results=[]
    for b,count in ((1,801),(64,101)):
        order=list(calls)
        ids=rng.choice(len(s),(count+10,b),replace=False)
        for i,ix in enumerate(ids):
            q=s[ix]
            rng.shuffle(order)
            for method in order:
                fun=calls[method]
                t=time.perf_counter_ns()
                service(q,k,values=fun(q))
                dt=(time.perf_counter_ns()-t)*1e-9
                if i>=10:
                    raw.append(dict(batch=b,rep=i-10,model=method,seconds=dt))
        for method in calls:
            a=[r['seconds'] for r in raw if r['batch']==b and r['model']==method]
            m,u,v=np.percentile(a,[50,95,99])
            results.append(dict(batch=b,model=method,n=len(a),median_s=m,mean_s=np.mean(a),p95_s=u,p99_s=v))
            print(results[-1],flush=True)
    write(E/'cache_timing.csv',results)
    write(E/'cache_raw.csv',raw)

if __name__=='__main__':
    main()
