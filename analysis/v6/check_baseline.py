"""Read-only round 3 audit for adaptive_gnn e0396c4. No files are regenerated.
Run python -B analysis/v6/check_baseline.py [path_to_adaptive_gnn] [--trace]
The optional trace replays uncorrected BP on existing BP10 failures and seed 0
on three illustrative shots per rate. Use the paper environment for replay.
"""
from pathlib import Path
import os, sys
sys.dont_write_bytecode=True
args=[a for a in sys.argv[1:] if a!='--trace']
root=Path(args[0]).resolve() if args else Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
os.chdir(root)
import json, math, re
import numpy as np
from scipy.stats import norm, binomtest
from scipy.stats import t as student
import make_tables as mt

def read(name):
    return json.loads(Path(f'results/{name}.json').read_text(encoding='utf-8'))

def validate(data, rec):
    assert len(data)==rec['shots'] and data.sum()==rec['failures']
    assert abs(data.mean()-rec['ler'])<1e-10
    if 'ci' in rec:
        assert np.allclose(rec['ci'],mt.wilson(data.sum(),len(data)),atol=1e-7)

def paired(a,b):
    x,y=int((a&~b).sum()),int((b&~a).sum())
    # Two-sided continuity-corrected McNemar test used in v5.
    prob=2*norm.sf(max(0,abs(x-y)-1)/math.sqrt(x+y)) if x+y else 1.
    assert math.isclose(mt.mcnemar(a,b)[2],prob,rel_tol=1e-8)
    return x,y,float(prob)

def adjust(p):
    order=np.argsort(p)
    return np.minimum(1.,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))[np.argsort(order)]

pvals=[]
for split in ('test_p04','test_p06'):
    fs=np.load(f'results/failure_sets/{split}_failures.npz')
    comp=np.load(f'results/components/{split}_failures.npz')
    a,b=fs['bp10'],fs['bposd']
    print(split,'BP, OSD, both',a.sum(),b.sum(),(a&b).sum(),'directional',(a&b).sum()/b.sum(),(a&b).sum()/a.sum())
    assert np.array_equal(a,np.load(f'results/headline_v2/{split}_bp_fail.npy'))
    gains=[]
    for i in range(5):
        name=f'gnn_bp10_s{i}'
        c=fs[name]
        assert np.array_equal(c,comp[name+'_x']|comp[name+'_z'])
        pvals.append(paired(a,c)[2])
        gains.append(100*(1-c.sum()/a.sum()))
        print(i,'X Z both any',*(int(m.sum()) for m in [comp[name+'_x'],comp[name+'_z'],comp[name+'_x']&comp[name+'_z'],c]))
        h=read(f'headline_v2/seed{i}')
        assert min(h['history'],key=lambda e:e['val_failures'])['epoch']==h['best_epoch']
    print('relative gain, sample SD',np.mean(gains),np.std(gains,ddof=1))
print('largest adjusted headline p',max(adjust(pvals)))
d=read('tables_v2/decomposition')['results']
f=np.load('results/tables_v2/decomposition_failures.npz')
for key in d:
    validate(f[key],d[key])
    print(key,f[key].sum())
pvals=[]
d=read('tables_v2/gnn_vs_bposd')['points']
f=np.load('results/tables_v2/gnn_vs_bposd_failures.npz')
for p,v in d.items():
    a=f[f'p{p}_bposd']
    validate(a,v['bposd'])
    for seed,rec in v['gnn'].items():
        b=f[f'p{p}_{seed}']
        validate(b,rec)
        assert b.sum()>a.sum()
        pvals.append(paired(a,b)[2])
print('Holm worse',list(d),(adjust(pvals).reshape(-1,5)<.05).sum(1))
d=read('tables_v2/oracle_mean')['cells']
f=np.load('results/tables_v2/oracle_mean_failures.npz')
pvals=[]
for key,v in d.items():
    a,b=f[key+'_mean'],f[key+'_oracle']
    validate(a,v['mean'])
    validate(b,v['oracle'])
    discord=paired(a,b)
    if v['code']=='72_12_6' or v['p']!=.04:
        pvals.append(discord[2])
    print(key,a.sum(),b.sum(),discord[:2],round(100*(1-b.sum()/a.sum()),2))
    if v['sigma']==1.:
        p=v['p']
        z=math.log(.5/p)+.5
        print('E[capped p_i]',p*norm.cdf(z-1)+.5*norm.sf(z),'Wilson 95%',v['mean']['ci'],v['oracle']['ci'])
print('largest Holm p, 9 oracle comparisons',max(adjust(pvals)))
d=read('drift/drift')
f=np.load('results/drift/drift_failures.npz')
pvals=[]
for vol,v in d['results'].items():
    patterns={}
    for k in ['oracle','stale','mean','empir']+[f'gnn_s{i}' for i in d['seeds']]:
        arr=f[f'vol{vol}_{k}'].reshape(-1)
        validate(arr,v[k])
        patterns[k]=arr.reshape(20,2500).sum(1)
        assert np.array_equal(patterns[k],v[k]['per_stream_failures'])
    gn=np.mean([patterns[f'gnn_s{i}'] for i in d['seeds']],axis=0)
    for k in ('stale','empir'):
        better,worse=(gn<patterns[k]).sum(),(gn>patterns[k]).sum()
        assert better==v['sign_tests']['gnn_vs_'+k]['gnn_better'] and worse==v['sign_tests']['gnn_vs_'+k]['gnn_worse']
        pvals.append(binomtest(better,better+worse).pvalue)
    print('vol',vol,'oracle,stale,mean,empir,GNN',*[round(patterns[k].mean()/2500,6) for k in ['oracle','stale','mean','empir']],gn.mean()/2500)
    if float(vol)==0:
        rates=patterns['oracle']/2500
        print('oracle, pooled Wilson',v['oracle']['ci'],'approximate stream t interval',student.interval(.95,19,loc=rates.mean(),scale=rates.std(ddof=1)/math.sqrt(20)))
print('largest Holm p, drift',max(adjust(pvals)))
for tag in ['p010','paper_points']:
    for key,v in read('circuit_v2/oracle_v4_'+tag).items():
        f=np.load(f'results/circuit_v2/oracle_v4_{tag}_{key}_failures.npz')
        for k in ['mean','oracle']:
            assert np.array_equal(f[k].reshape(-1,500).sum(1),v['per_profile_failures'][k])
            assert f[k].sum()==v[k+'_failures']
        print('circuit',key,f['mean'].sum(),f['oracle'].sum(),paired(f['mean'],f['oracle']))
print(mt.numbers_circuit())
for v in ('reviewed','v5'):
    tex=Path(f'paper/{v}/STAR_GNN_BB_{v}.tex').read_text(encoding='utf-8')
    abstract=tex.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0]
    conclusion=tex.split(r'\section{Conclusion}')[1].split(r'\section*')[0]
    print(v,'whitespace tokens excl. comments and label',*[len(re.sub(r'\\label\{.*?\}|(?m:^\s*%.*$)','',x).split()) for x in (abstract,conclusion)])
    labels=set(re.findall(r'\\label\{([^}]+)\}',tex))
    print('unresolved refs',set(re.findall(r'\\(?:eq)?ref\{([^}]+)\}',tex))-labels)
    keys=set(re.findall(r'@\w+\{([^,]+),',Path(f'paper/{v}/references.bib').read_text(encoding='utf-8')))
    cites={e.strip() for g in re.findall(r'\\cite\{([^}]+)\}',tex) for e in g.split(',')}
    print('missing bib',cites-keys,'unused count',len(keys-cites))

if '--trace' not in sys.argv:
    sys.exit(0)

import torch
import audit_mechanism as mech
torch.set_num_threads(2)
for split in ['test_p04','test_p06']:
    raw=np.load(f'data/headline_v2/{split}.npz')
    fs=np.load(f'results/failure_sets/{split}_failures.npz')
    comp=np.load(f'results/components/{split}_failures.npz')
    report=json.loads(Path(f'results/mechanism/{split}.json').read_text())
    bp=fs['bp10']
    assert np.array_equal(bp,comp['bp10_z'])
    hx,hz,lx=[raw[k].astype(np.uint8) for k in ('hx','hz','lx')]
    z=raw['z_errors'].astype(np.uint8)
    assert (hz.sum(1)==6).all() and not ((hx @ hz.T)%2).any() and not ((lx @ hz.T)%2).any()
    sym=((z@hz.T)==3).any(1)
    half=sym & (z.sum(1)==3)
    print(split,len(bp),'BP failures',sum(map(int,bp)),'overlap indicator',sym.sum(),'of which BP failures',(sym&bp).sum())
    print('weight 3 flagged',half.sum(),'other weight 3 BP fails',(bp&~sym&(z.sum(1)==3)).sum(),'of', (~sym&(z.sum(1)==3)).sum())
    print('flagged failures', {k:int(fs[k][half].sum()) for k in ['bp10','bp100','bposd']+[f'gnn_bp10_s{i}' for i in range(5)]})
    ze=z[bp]
    sx=(ze@hx.T)&1
    assert np.array_equal(sx,raw['syndromes'][bp,:len(hx)])
    p=raw['p_values'][bp].astype(np.float32)
    llr=np.outer(np.log((1-p)/p),np.ones(hx.shape[1],np.float32))
    dec=mech.MinSumBPDecoder(hx,max_iter=100,alpha=0.8)
    with torch.no_grad():
        hd=mech.trace(dec,torch.tensor(sx,dtype=torch.float32),torch.from_numpy(llr),100)
    lab,early=mech.classify(hd,hx,lx,ze,sx)
    counts=mech.summarize(lab!='ok',lab,sym[bp])
    assert counts==report['bp10']['classes']
    print('classes',counts)
    print('half classes',np.unique(lab[half[bp]],return_counts=True))
    fail100=((hd[-1]@hx.T%2)!=sx).any(1) | (((hd[-1]^ze)@lx.T)%2).any(1)
    assert np.array_equal(fail100,fs['bp100'][bp])
    osd=fs['bposd'][bp]
    print('seed | repairs Z / joint | slow Z / joint | BP100 succeeds | OSD succeeds | both fail | new failures | joint slow %')
    correct_by100=np.zeros(len(ze),bool)
    for step in hd[10:]:
        correct_by100 |= ((step@hx.T%2)==sx).all(1) & ~(((step^ze)@lx.T)%2).any(1)
    for i in range(5):
        k=f'gnn_bp10_s{i}'
        assert np.array_equal(fs[k],comp[k+'_any']) and np.array_equal(fs[k],np.load(f'results/headline_v2/seed{i}_{split}_gnn_fail.npy'))
        rz=~comp[k+'_z'][bp]
        r=~fs[k][bp]
        assert mech.summarize(rz,lab,sym[bp])==report['gnn'][f's{i}']['fixed']
        print(i,rz.sum(),r.sum(),(rz&(lab=='slow')).sum(),(r&(lab=='slow')).sum(),(r&~fail100).sum(),(r&~osd).sum(),(r&fail100&osd).sum(),(fs[k]&~bp).sum(),round(100*(r&(lab=='slow')).sum()/r.sum(),2))
        print("slow repairs with any logically valid BP iterate 11..100", (r & (lab=="slow") & correct_by100).sum(), "Z repair lost to X at",np.flatnonzero(bp & ~comp[k+'_z'] & fs[k]))
        if i==0:
            for g in (r&(lab=='slow')&~fail100, r&fail100&osd,half[bp]):
                if not g.any(): continue
                j=np.where(g)[0][0]
                unsat=((hd[:,j]@hx.T%2)!=sx[j]).sum(1)
                print('zero-based shot',np.where(bp)[0][j],lab[j],'Z support',np.flatnonzero(ze[j]),'unsatisfied 1..15,100',unsat[:15],unsat[-1])
    print("slow repairs also decoded by OSD, BP100, and slow repairs still failing both")
    for i in range(5):
        g=~fs[f'gnn_bp10_s{i}'][bp] & (lab=='slow')
        print(i, (g&~osd).sum(),(g&~fail100).sum(),(g&fail100&osd).sum())
    # Check every 3+3 partition of each generator in H_z. A row permutation
    # relabels checks. Enumerate all variable permutations on each half.
    from itertools import permutations, combinations
    def signature(cols):
        return min(tuple(sorted((hx[:,perm]@np.array([1,2,4])).tolist())) for perm in permutations(cols))
    n_iso=0
    for row in hz:
        support=tuple(np.flatnonzero(row))
        for rest in combinations(support[1:],2):
            a=(support[0],)+rest
            b=tuple(k for k in support if k not in a)
            assert np.array_equal(hx[:,a].sum(1)%2,hx[:,b].sum(1)%2)
            n_iso+=int(signature(a)==signature(b))
    print('isomorphic partitions',n_iso,'of',10*len(hz))
    # Inspect a few example trajectories, using the existing seed 0 checkpoint.
    from torch_geometric.loader import DataLoader
    from copy import copy
    h=mech.H.Harness()
    select=np.array([17,158,854] if split=='test_p04' else [16,147,55])
    small=copy(h.splits[split])
    for k in ['llr','syn','ze','xe','pv']:
        setattr(small,k,getattr(small,k)[select])
    small.shots=len(select)
    model=mech.load_gnn(0)
    corr=h.gnn_corrections(model,DataLoader(h.graphs(small),batch_size=3,shuffle=False))
    with torch.no_grad():
        choices=np.searchsorted(np.flatnonzero(bp),select)
        corrected=mech.trace(dec,torch.tensor(sx[choices],dtype=torch.float32),torch.from_numpy(llr[choices])+corr,10)
    for u,j in enumerate(choices):
        synd=sx[j]
        def misses(path):
            return ((path@hx.T%2)!=synd).sum(1)
        def logic(e):
            return int((((e^ze[j])@lx.T)%2).sum()) if not misses(e[None,:])[0] else None
        un=misses(hd[:,j])
        gn=misses(corrected[:,u])
        assert (logic(corrected[-1,u])!=0)==comp['gnn_bp10_s0_z'][select[u]]
        print('shot',select[u],'first BP match',un.argmin()+1 if un.min()==0 else None,'logical bits BP100',logic(hd[-1,j]),'GNN unsat',gn,'GNN logical bits',logic(corrected[-1,u]),'OSD fails',osd[j])
        if half[select[u]]:
            row=np.flatnonzero(hz[(hz@ze[j])==3][0])
            print('generator',row,'delta on support',corr[u,row].numpy())
