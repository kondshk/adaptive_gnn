"""Shot-paired summaries and first-match diagnostics for a frozen replication."""
import csv
import numpy as np
from replication_paths import R,CODES as BY_LENGTH

CODES=list(BY_LENGTH.values())
N=20000
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def write(path,records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
def group(d,name):
    if name in d:
        return [name]
    return [name.replace('fast_',f'fast{i}_').replace('deep_',f'deep{i}_') for i in range(5)]
def pair(a,b,rng):
    d=b.mean(0)-a.mean(0)
    assert len(d)==N and np.allclose(5*d,np.rint(5*d))
    vals,counts=np.unique(np.rint(5*d).astype(int),return_counts=True)
    boots=rng.multinomial(N,counts/N,size=20000)
    lo,hi=np.quantile((boots@vals)*(20./N),[.025,.975])
    return dict(ler=a.mean(),ref_ler=b.mean(),gain_pp=d.mean()*100,low_pp=lo,high_pp=hi,
                relative_gain_pct=d.mean()*100/b.mean(),repairs=(~a&b).sum(1).mean(),
                losses=(a&~b).sum(1).mean(),better_seeds=int((a.sum(1)<b.sum(1)).sum()))

def report(code):
    folder=R/code
    if not (folder/'masks.npz').exists():
        return
    rng=np.random.default_rng(106000+int(code.split('_')[0]))
    d=dict(np.load(folder/'masks.npz'))
    it=dict(np.load(folder/'iterations.npz'))
    for row in rows(folder/'counts.csv'):
        m=row['model']
        assert d[m].shape==(N,) and int(d[m].sum())==int(row['failures'])
        assert int(d[m+'_mismatch'].sum())==int(row['mismatch'])
        assert not (d[m+'_mismatch']&~d[m]).any()
        if m.startswith('early_'):
            assert np.isclose(it[m][0].mean(),float(row['mean_z']))
            assert np.isclose(it[m][1].mean(),float(row['mean_x']))
            same=m.replace('early_','fixed_')
            untouched=(it[m]==int(m.split('_')[-1])).all(0)
            assert np.array_equal(d[same][untouched],d[m][untouched])
    names=['OSD']
    summary=[]
    pairs=[]
    for policy in ('fixed','early'):
        names.extend(policy+'_'+model for model in
                     ['BP_6','BP_10','BP_15','BP_24','BP_100','fast_6','fast_10',
                      'deep_10','deep_15','deep_100','freq_10'])
    groups={}
    for name in names:
        keys=group(d,name)
        a=np.stack([d[k] for k in keys])
        groups[name]=a
        mismatch=np.stack([d[k+'_mismatch'] for k in keys])
        means=a.mean(1)
        work=np.stack([it[k] for k in keys]) if keys[0] in it else None
        summary.append(dict(code=code,model=name,shots=N,seeds=len(keys),ler=a.mean(),
              training_sd=means.std(ddof=1) if len(keys)>1 else '',
              counts=' '.join(str(i) for i in a.sum(1)),preliminary=bool((a.sum(1)<100).any()),
              mismatch_ler=mismatch.mean(),logical_only_ler=(a&~mismatch).mean(),
              z_steps=work[:,0].mean() if work is not None else '',
              x_steps=work[:,1].mean() if work is not None else ''))
    for name,a in groups.items():
        if name=='OSD':continue
        policy,kind,step=name.split('_')
        refs=[]
        if kind in ('fast','deep','freq'):
            refs+=[policy+'_BP_'+step,policy+'_BP_10',policy+'_BP_15',policy+'_BP_100','OSD',policy+'_freq_10']
        if policy=='early':
            refs+=['fixed_'+kind+'_'+step]
        for tag in dict.fromkeys(refs):
            if name==tag:continue
            b=groups[tag]
            info=pair(a,b,rng)
            assert np.isclose(info['repairs']-info['losses'],N*info['gain_pp']/100)
            pairs.append(dict(code=code,model=name,ref=tag,**info))
    write(folder/'summary.csv',summary)
    write(folder/'paired.csv',pairs)
    for row in summary:
        print(code,row['model'],round(float(row['ler'])*100,3),str(row['z_steps'])[:5])

if __name__=='__main__':
    for code in CODES:
        report(code)
