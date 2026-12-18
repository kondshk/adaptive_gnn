"""Paired, order-randomized deployment measurements with identical stopping rules."""
import time,json
from replication_engine import *
from replication_eval import frequency,classify
from optuna_cache import Hybrid
from optuna_confirm import scale
from benchmark import hardware

def timed(calls,s,seed,raw,small=False,offset=0):
    for b,n in ([(1,301),(64,61)] if small else [(1,501),(64,101)]):
        rng=np.random.default_rng(107000+offset+s.shape[1]*100+seed*2+int(b==64))
        order=list(calls)
        ids=rng.choice(len(s),size=(n+10,b),replace=False)
        for i,ix in enumerate(ids):
            q=s[ix]
            rng.shuffle(order)
            for name in order:
                fun=calls[name]
                start=time.perf_counter_ns()
                fun(q)
                delta=time.perf_counter_ns()-start
                if i>=10:
                    raw.append(dict(seed=seed,batch=b,pair=i-10,model=name,ns=delta))

def aggregate(raw,target,name='runtime'):
    by={}
    for r in raw:
        for key in [r['seed'],'all']:
            by.setdefault((key,r['batch'],r['model']),[]).append(r['ns'])
    metrics=[]
    for (seed,b,model),times in by.items():
        x=np.asarray(times)*1e-9
        q,hi,tail=np.quantile(x,[.5,.95,.99])
        metrics.append(dict(seed=seed,batch=b,model=model,n=len(x),median_s=q,
                            mean_s=x.mean(),p95_s=hi,p99_s=tail))
    write(target/(name+'_raw.csv'),raw)
    write(target/(name+'.csv'),metrics)
    for b in [1,64]:
        print('median seconds',b,[(r['model'],round(r['median_s'],8)) for r in metrics
                                if r['batch']==b and r['seed']=='all'],flush=True)

@torch.no_grad()
def run(n):
    code=matrices(n)
    eng=Engine(code)
    folder=R/CODES[n]
    if (folder/'runtime.csv').exists():
        raise FileExistsError('refusing to replace a completed run')
    meta=read(folder/'data.json')
    s,z,x=samples(code,meta['shots'],meta['generator'])
    masks=dict(np.load(folder/'masks.npz'))
    cfg=read(E/'frozen.json')
    estimates=frequency()
    setup=[]
    accuracy=[]
    raw=[]
    audit={}
    for seed in SEEDS:
        calls={}
        serial=serial_pair(code)
        calls['OSD']=lambda q:osd(serial,q)
        fast=load(verify('fast',seed))
        t=time.perf_counter()
        lut=scale(make_table(fast,P),cfg['fast']['scale'],P)
        rec=dict(seed=seed,fast_setup=time.perf_counter()-t)
        if n==72:
            net=load(verify('winner',seed))
            t=time.perf_counter()
            hybrid=Hybrid(net,cfg['winner']['scale'],P)
            info=hybrid.build(5)
            rec.update(deep_setup=time.perf_counter()-t,cache_keys=info['entries'])
            v,misses=hybrid.lookup(s)
            rec['cache_hits']=len(s)-misses
        setup.append(rec)
        for early in (False,True):
            p='early' if early else 'fixed'
            for cap in [6,10,15,100]:
                calls[f'{p}_BP_{cap}']=lambda q,k=cap,a=early:eng.run(q,k,a)[0]
            calls[p+'_fast_6']=lambda q,a=early:eng.run(q,6,a,lut=lut)[0]
            calls[p+'_freq_10']=lambda q,a=early:eng.run(q,10,a,lut=estimates)[0]
            if n==72:
                key=f'{p}_deep{seed}_15'
                hh,_=eng.run(s,15,early,v=v)
                m,l=classify(code,hh,z,x)
                audit[key]=m|l
                accuracy.append(dict(model=key,cached=int(audit[key].sum()),direct=int(masks[key].sum()),
                                     different_flags=int(np.count_nonzero(audit[key]!=masks[key]))))
                calls[p+'_deep_15']=lambda q,a=early:eng.run(q,15,a,v=hybrid.lookup(q)[0])[0]
        for key,f in calls.items():
            ref=key.replace('_fast_',f'_fast{seed}_').replace('_deep_',f'_deep{seed}_')
            expected=(audit if '_deep_' in key else masks)[ref]
            for tail in [1,64]:
                a,b=classify(code,f(s[:tail]),z[:tail],x[:tail])
                assert np.array_equal(a|b,expected[:tail]),(n,seed,key)
        timed(calls,s,seed,raw,small=(n>72))
        print('timed',n,seed,flush=True)
    write(folder/'setup.csv',setup)
    if audit:
        write(folder/'deep_agreement.csv',accuracy)
        np.savez_compressed(folder/'deep_cache.npz',**audit)
    (folder/'hardware.json').write_text(json.dumps(dict(**hardware(),compiler=subprocess.check_output(
        ['g++','-dumpfullversion'],text=True).strip()),indent=2)+'\n')
    aggregate(raw,folder)

if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    for n in ([int(a) for a in sys.argv[1:]] or CODES):
        run(n)
