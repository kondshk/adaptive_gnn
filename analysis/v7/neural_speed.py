"""Independent development check, fixed comparisons, no training or test-set access."""
import csv
import json
import random
import time
from neural_screen import (torch, np, DEST, P, SCALES, load, predict, make_table, scaled,
                           Server, Native, write, flags, base_array)
from fast import simulate, serial, decode_serial, model_prior, model_for, inputs, priors, H, CODE
from local_control import fit
from lookup_bound import expansion
from benchmark import hardware

SEED=83004
N=20000
MODELS=('A4','deep','bce','narrow')


def select():
    with (DEST/'validation.csv').open() as f:
        rows=list(csv.DictReader(f))
    # Check each architecture at the same two fixed downstream budgets.
    out={}
    for name in MODELS:
        for k in [6,10]:
            r=min((r for r in rows if r['model']==name and int(r['steps'])==k),
                  key=lambda r:(int(r['failures']),abs(float(r['scale'])-1.),float(r['scale'])))
            out[name,k]=float(r['scale'])
    return out


def interval(diff,rng):
    vals,counts=np.unique(diff,return_counts=True)
    reps=rng.multinomial(len(diff),counts/len(diff),size=20000)
    lo,hi=np.quantile(reps@vals*(100/len(diff)),[.025,.975])
    return float(lo),float(hi)


def original(native,out,syn,z,x):
    """One common correction multiplier selected across all original seeds."""
    val=H.Split('val_p04',CODE)
    vs=val.syn.astype('uint8')
    assert np.allclose(val.pv,P)
    def predict_shared(net,s):
        chunks=[]
        for start in range(0,len(s),512):
            args=inputs(s[start:start+512],P,'cuda')
            chunks.append(priors(net,*args)[0].cpu().numpy())
        return np.ascontiguousarray(np.vstack(chunks))
    def score(s,values,g,zz,xx):
        v=scaled(values,g)
        return flags(native.decode(s,v,v),zz,xx)
    nets=[model_for('V6_'+str(i)).cuda() for i in range(5)]
    rows=[]
    for seed,net in enumerate(nets):
        v=predict_shared(net,vs)
        for g in SCALES:
            rows.append(dict(seed=seed,scale=g,failures=int(score(vs,v,g,val.ze,val.xe).sum())))
    write(out/'original_validation.csv',rows)
    gain=min(SCALES,key=lambda g:(sum(r['failures'] for r in rows if r['scale']==g),abs(g-1.),g))
    mm={}
    for i,net in enumerate(nets):
        v=predict_shared(net,syn)
        for tag,g in [('raw',1.),('scaled',gain)]:
            mm[f'original_{tag}_{i}']=score(syn,v,g,z,x)
    return gain,mm


def compare(masks):
    rng=np.random.default_rng(83005)
    rows=[]
    for name,f in masks.items():
        for tag in ('BP10','BP24','A4_10_raw','hist_10','BP6'):
            ref=masks[tag]
            d=ref.astype(int)-f.astype(int)
            lo,hi=interval(d,rng)
            rows.append(dict(model=name,n=len(f),failures=int(f.sum()),ler=float(f.mean()),
                             against=tag,repairs=int((d>0).sum()),losses=int((d<0).sum()),
                             gain_pp=d.mean()*100,lo_pp=lo,hi_pp=hi))
        print(name,f.sum(),round(f.mean()*100,3),flush=True)
    return rows


def benchmark(calls,syn):
    meta=hardware()
    raw=[]
    timings=[]
    for batch,count in [(1,501),(64,101)]:
        # Same randomized inputs and shuffled execution order for all methods.
        order=random.Random(84000+batch)
        ids=np.random.default_rng(85000+batch).choice(len(syn),(count+10,batch),replace=False)
        names=list(calls)
        for rep,index in enumerate(ids):
            s=syn[index]
            order.shuffle(names)
            for name in names:
                start=time.perf_counter_ns()
                calls[name](s)
                dt=(time.perf_counter_ns()-start)*1e-9
                if rep>=10:
                    raw.append(dict(batch=batch,rep=rep-10,model=name,seconds=dt))
        for name in calls:
            a=np.array([r['seconds'] for r in raw if r['model']==name and r['batch']==batch])
            q1,med,q3=np.percentile(a,[25,50,75])
            timings.append(dict(batch=batch,model=name,reps=count,q25_s=q1,median_s=med,
                                q75_s=q3,mean_s=a.mean(),per_shot_s=med/batch))
            print(batch,name,round(med,8),flush=True)
    return meta,raw,timings


@torch.no_grad()
def run():
    out=DEST/'dev04'
    if (out/'masks.npz').exists():
        raise FileExistsError('Development outcomes already stored')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    scales=select()
    print(scales,flush=True)
    nets={name:load(name) for name in MODELS}
    tables={name:make_table(net,P) for name,net in nets.items() if name!='deep'}
    setup={}
    for name in tables:
        samples=[]
        for _ in range(11):
            t=time.perf_counter()
            scaled(make_table(nets[name],P),scales[name,6])
            samples.append(time.perf_counter()-t)
        setup[name]=float(np.median(samples))
    # Frozen statistical comparator from the earlier study, no tuning here.
    offsets=fit()['hist']
    hist=base_array(tables['A4'],P)
    hist[expansion()]=(hist[expansion()]+.75*offsets).astype(np.float32)
    syn,z,x=simulate(P,N,SEED)
    plain=base_array(syn,P)
    native=Native()
    runner=Server(P,tables['A4'])
    masks={}
    calls={}
    for k in [6,10,24]:
        calls['BP'+str(k)]=lambda s,k=k: runner(s,k)
    calls['hist_10']=lambda s,svc=Server(P,hist):svc(s,10,table=True)
    pair=serial(float(np.float32(P)),100)
    calls['OSD']=lambda s:decode_serial(pair,s)
    for name,tab in tables.items():
        for k in (6,10):
            key=f'{name}_{k}'
            g=scales[name,k]
            service=Server(P,scaled(tab,g))
            calls[key]=lambda s,k=k,svc=service:svc(s,k,table=True)
            if k==10:
                masks[key+'_raw']=flags(runner(syn,10,values=native.lookup(syn,tab)),z,x)
    # Direct model and table agree on BP hard estimates, checked on a subset.
    for name,tab in tables.items():
        ss=syn[:512]
        direct=predict(nets[name],ss,'cpu')
        reference=native.lookup(ss,tab)
        assert np.max(np.abs(direct-reference))<1e-5
        for k in [6,10]:
            h=runner(ss,k,values=scaled(direct,scales[name,k]))
            assert np.array_equal(h,calls[f'{name}_{k}'](ss))
    for name,call in calls.items():
        masks[name]=flags(call(syn),z,x)
    deep=nets['deep']
    values=predict(deep.to('cuda'),syn,'cuda')
    deep.cpu()
    masks['deep_10_raw']=flags(runner(syn,10,values=values),z,x)
    for k in [6,10]:
        key=f'deep_{k}'
        g=scales['deep',k]
        masks[key]=flags(runner(syn,k,values=scaled(values,g)),z,x)
        calls[key]=lambda s,k=k,g=g:runner(s,k,values=scaled(model_prior(deep,s,P,True),g))
        assert np.array_equal(flags(calls[key](syn[:128]),z[:128],x[:128]),masks[key][:128])
    # Check BP-10 against the separate raw kernel without the zero shortcut.
    np.testing.assert_array_equal(native.decode(syn,plain,plain),calls['BP10'](syn))
    gain,extra=original(native,out,syn,z,x)
    masks.update(extra)
    stats=compare(masks)
    meta,raw,timing=benchmark(calls,syn)
    meta.update(p=P,seed=SEED,shots=N,bias=20,original_scale=gain,scales={f'{m}_{k}':v for (m,k),v in scales.items()},
                parameters={n:sum(p.numel() for p in net.parameters()) for n,net in nets.items()},
                setup_s=setup,
                train_seed=0,bootstrap_seed=83005,bootstrap_draws=20000)
    (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    write(out/'timing.csv',timing)
    write(out/'raw.csv',raw)
    write(out/'paired.csv',stats)
    np.savez_compressed(out/'masks.npz',**masks)


if __name__=='__main__':
    run()
