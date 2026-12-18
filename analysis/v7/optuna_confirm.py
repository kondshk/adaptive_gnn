"""Freeze Optuna settings, repeat training and evaluate on disjoint random samples."""
from pathlib import Path
import csv,hashlib,json,time,sys
import numpy as np
import torch
from optuna_search import D,WORK,P,Validation,train,store,load,init,data,write,Native,make_table,base_array,Server
from fast import simulate, inputs, priors, flags, model_for, serial, decode_serial, model_prior
from lookup_bound import expansion
from local_control import fit
from benchmark import hardware
from neural_screen import load as previous

E=D/'confirm'
RATES=(4,2,6)
SHOTS=20000

def read(f):
    return json.loads(f.read_text())

def freeze():
    E.mkdir(parents=True,exist_ok=True)
    rows=[]
    settings=[]
    for f in sorted(D.glob('t[0-9]*/result.json')):
        t=f.parent
        r=read(f)
        c=read(t/'params.json')
        assert hashlib.sha256((t/'best.pt').read_bytes()).hexdigest()==r['sha256']
        rows.append(dict(trial=t.name,**c,gamma_used=c.get('gamma',''),**r))
        rows[-1].pop('gamma',None)
        if r['pruned']:
            continue
        with (t/'grid.csv').open() as stream:
            for item in csv.DictReader(stream):
                settings.append(dict(trial=t.name,depth=c['depth'],width=c['width'],steps=int(item['steps']),
                    scale=float(item['scale']),failures=int(item['failures'])))
    write(D/'trials.csv',rows)
    def pick(depth=None,k=None):
        return min((s for s in settings if (depth is None or s['depth']==depth) and (k is None or s['steps']==k)),
                   key=lambda r:(r['failures'],r['steps'],abs(r['scale']-1),r['scale'],r['trial']))
    target=pick()
    selected=dict(winner=target,fast=pick(3,6),shallow=pick(3,10),depth5=pick(5),depth7=pick(7))
    if (E/'frozen.json').exists():
        assert selected==read(E/'frozen.json')
    else:
        store(E/'frozen.json',selected)
    print('Frozen before confirmation',selected,flush=True)
    return selected

def folders(settings,label):
    row=settings[label]
    seeds=range(3) if label in ['winner','fast'] else [0]
    return [D/row['trial'] if not j else E/(row['trial']+'_s'+str(j)) for j in seeds]

def replicate(settings):
    sets,v=data('cuda')
    valid=Validation(v)
    for label in ('winner','fast'):
        for j,f in enumerate(folders(settings,label)[1:],1):
            if (f/'result.json').exists():
                continue
            params=read(folders(settings,label)[0]/'params.json')
            print('replicate',f.name,params,flush=True)
            stats=train(params,f,j,sets,valid)
            stats['sha256']=hashlib.sha256((f/'best.pt').read_bytes()).hexdigest()
            store(f/'result.json',stats)
            print(f.name,stats,flush=True)

@torch.no_grad()
def infer(net,s,p,reduced=True):
    net=net.cuda()
    chunks=[]
    for k in range(0,len(s),256):
        args=inputs(s[k:k+256],p,'cuda')
        chunks.append(priors(net,*args,reduced=reduced)[0].cpu().numpy())
    net.cpu()
    return np.ascontiguousarray(np.vstack(chunks))

def scale(v,g,p):
    if g==1.:
        return v
    base=base_array(v,p)
    return base+np.float32(g)*(v-base)

def assess(settings,rate,offsets):
    t0=time.perf_counter()
    file=E/f'outcomes_{rate:02d}.npz'
    if file.exists():
        print('using saved',file.name,flush=True)
        return
    p=rate/100
    seed=95000+rate
    s,z,x=simulate(p,SHOTS,seed)
    base=base_array(s,p)
    native=Native()
    out={}
    xhat={}
    def evaluate(v,k,shared=False):
        if k not in xhat:
            xhat[k]=native.hard(s,base,1,k)[0]
        zhat=native.hard(s,v,0,k)[0]
        return flags((zhat,native.hard(s,v,1,k)[0] if shared else xhat[k]),z,x)
    for k in sorted({6,10,15,24,100}|{r['steps'] for r in settings.values()}):
        out[f'BP{k}']=evaluate(base,k)
    out['OSD']=flags(decode_serial(serial(float(np.float32(p)),100),s),z,x)
    empirical=np.full(30856,base[0,0],np.float32)
    empirical[expansion()]=(float(base[0,0])+.75*offsets).astype('f')
    out['frequency10']=evaluate(native.lookup(s,empirical),10)
    cache={}
    checks=[]
    for label,row in settings.items():
        for j,folder in enumerate(folders(settings,label)):
            if folder not in cache:
                net=load(folder)
                if row['depth']==3:
                    lut=make_table(net,p)
                    v=native.lookup(s,lut)
                    ref=infer(net,s,p)
                    assert np.max(np.abs(v-ref))<1e-4
                    cache[folder]=v,ref
                else:
                    cache[folder]=infer(net,s,p),None
            v,ref=cache[folder]
            chan=scale(v,row['scale'],p)
            name=f'{label}_s{j}'
            k=row['steps']
            out[name]=evaluate(chan,k)
            if ref is not None:
                a=native.decode(s,chan,base,k)
                b=native.decode(s,scale(ref,row['scale'],p),base,k)
                assert np.array_equal(out[name],flags(a,z,x))
                checks.append(dict(rate=rate,label=name,max_prior_diff=float(np.max(np.abs(ref-v))),
                       different_vectors=int((np.stack(a)!=np.stack(b)).any(axis=(0,2)).sum()),
                       different_flags=int((out[name]!=flags(b,z,x)).sum())))
            if label=='winner':
                for alt in (10,100):
                    out[f'winner{alt}_s{j}']=evaluate(chan,alt)
            if label=='fast':
                out[f'fast10_s{j}']=evaluate(chan,10)
    for i in range(5):
        v=infer(model_for(f'V6_{i}'),s,p,False)
        out[f'original_s{i}']=evaluate(v,10,True)
    prev=infer(previous('deep'),s,p)
    out['prior_deep10']=evaluate(prev,10)
    out['prior_deep_matched']=evaluate(prev,settings['winner']['steps'])
    print('rate',rate,'generator',seed,'seconds',time.perf_counter()-t0,
          {name:int(f.sum()) for name,f in out.items()},flush=True)
    write(E/f'agreement_{rate:02d}.csv',checks)
    np.savez_compressed(file,**out)

def summary(settings):
    rows=[]
    pairs=[]
    rng=np.random.default_rng(96001)
    for r in RATES:
        data=np.load(E/f'outcomes_{r:02d}.npz')
        groups={}
        for name in data.files:
            tag=name.rsplit('_s',1)[0]
            groups.setdefault(tag,[]).append(data[name])
        for name,group in groups.items():
            vals=np.array(group).mean(1)
            rows.append(dict(rate=r/100,model=name,seeds=len(vals),shots=SHOTS,ler=vals.mean(),
                        sd=float(vals.std(ddof=1)) if len(vals)>1 else '',
                        failures_by_seed=' '.join(str(int(f.sum())) for f in group)))
        for name in ['winner','winner10','winner100','fast','fast10','shallow','depth5','depth7']:
            active=name if name in settings else ('fast' if name.startswith('fast') else 'winner')
            k=settings[active]['steps']
            if name in ('fast10','winner10','winner100'):
                k=100 if name=='winner100' else 10
            for tag in sorted({f'BP{k}','BP10','BP24','BP100','original','frequency10','OSD','prior_deep10','prior_deep_matched'}):
                model=np.array(groups[name],dtype=float)
                ref=np.array(groups[tag],dtype=float)
                diff=ref.mean(0)-model.mean(0)
                # Quantize to an integer grid only to merge equivalent rational differences (LCM 3,5 = 15).
                scaled=np.rint(15*diff).astype(int)
                assert np.allclose(scaled/15,diff)
                vals,counts=np.unique(scaled,return_counts=True)
                reps=rng.multinomial(SHOTS,counts/SHOTS,size=20000)
                lo,hi=np.quantile((reps@vals)*(100/(15*SHOTS)),[.025,.975])
                pairs.append(dict(rate=r/100,model=name,steps=k,ref=tag,ler=model.mean(),ref_ler=ref.mean(),
                                  gain_pp=100*diff.mean(),lo_pp=lo,hi_pp=hi,relative_percent=100*diff.mean()/ref.mean()))
    write(E/'summary.csv',rows)
    write(E/'pairs.csv',pairs)

@torch.no_grad()
def timing(settings):
    s,*_=simulate(P,SHOTS,95004)
    n=Native()
    base=base_array(s,P)
    zero=np.zeros(30856,np.float32)
    basic=Server(P,zero)
    calls={}
    setup={}
    def normal(s,k,values=None):
        if s.max()>1:
            raise ValueError('Binary input only')
        return basic(s,k,values=values)
    for k in sorted({6,10,15,24,100}|{r['steps'] for r in settings.values()}):
        calls[f'BP{k}']=lambda s,k=k:normal(s,k)
    pair=serial(float(np.float32(P)),100)
    calls['OSD']=lambda s:decode_serial(pair,s)
    for label in ['winner','fast','shallow']:
        row=settings[label]
        net=load(folders(settings,label)[0])
        g,k=row['scale'],row['steps']
        if row['depth']==3:
            times=[]
            for _ in range(7):
                t=time.perf_counter()
                tab=scale(make_table(net,P),g,P)
                times.append(time.perf_counter()-t)
            setup[label]=float(np.median(times))
            svc=Server(P,tab)
            calls[label]=lambda s,k=k,svc=svc:svc(s,k,table=True)
        else:
            calls[label]=lambda s,k=k,net=net,g=g:normal(s,k,values=scale(model_prior(net,s,P,True),g,P))
        ss=s[:128]
        ref=n.decode(ss,scale(model_prior(net,ss,P,True),g,P),base[:128],k)
        assert np.array_equal(ref,calls[label](ss))
    rng=np.random.default_rng(96002)
    raw=[]
    stats=[]
    for b,count in [(1,501),(64,101)]:
        ids=rng.choice(SHOTS,(count+10,b),replace=False)
        order=list(calls)
        for i,ix in enumerate(ids):
            rng.shuffle(order)
            ss=s[ix]
            for name in order:
                f=calls[name]
                t=time.perf_counter_ns()
                f(ss)
                dt=(time.perf_counter_ns()-t)*1e-9
                if i>=10:
                    raw.append(dict(model=name,batch=b,rep=i-10,seconds=dt))
        for name in calls:
            vals=[r['seconds'] for r in raw if r['batch']==b and r['model']==name]
            q,m,u=np.percentile(vals,[25,50,75])
            stats.append(dict(model=name,batch=b,n=count,median_s=m,q25_s=q,q75_s=u,mean_s=np.mean(vals)))
    write(E/'timing.csv',stats)
    write(E/'raw.csv',raw)
    store(E/'timing_meta.json',dict(**hardware(),setup_s=setup))
    print('timing complete',flush=True)

def main():
    if D == (Path(__file__).resolve().parents[2]/'results/v7/optuna_v1').resolve():
        raise ValueError("Set BB_STUDY_DIR to your new search directory")
    init()
    settings=freeze()
    replicate(settings)
    offsets=fit()['hist']
    for rate in RATES:
        assess(settings,rate,offsets)
    summary(settings)
    timing(settings)
    print('CONFIRMED',flush=True)

if __name__=='__main__':
    main()
