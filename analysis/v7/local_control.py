"""Exploratory non-neural controls. Select on validation, evaluate once at p=.04."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from fast import H, CODE, HX, MX, Native, write, model_for, make_table, base_array, flags, simulate
from fast import torch, serial, decode_serial, inputs, priors, DEST
from lookup_bound import lookup, expansion
import numpy as np
from scipy.stats import binomtest

P=.04
SEED=82004
GRID=(0.,.025,.05,.1,.15,.2,.25,.3,.4,.5,.75,1.)


def keys(syn):
    s=syn[:,:MX].astype(np.uint8)
    # Chunk to bound histogram working memory.
    i=np.vstack([lookup(HX.astype(np.uint8),s[k:k+256])[1] for k in range(0,len(s),256)])
    return {'count':(s@HX.astype(np.uint8)).astype(np.int64),'hist':i}


def fit():
    parts=[H.Split(name,CODE) for name in ['train_p02','train_p03']]
    s=np.vstack([p.syn for p in parts])
    z=np.vstack([p.ze for p in parts])
    assert s.shape==z.shape==(8000,72)
    tables={}
    for name,idx in keys(s).items():
        size=4 if name=='count' else len(expansion())
        n=np.bincount(idx.ravel(),minlength=size)
        hits=np.bincount(idx.ravel(),weights=z.ravel(),minlength=size)
        # Pooled conditional log odds relative to the training marginal.
        # One pseudo-observation at that marginal gives unseen keys zero offset.
        mu=z.mean(dtype=np.float64)
        prob=(hits+mu)/(n+1.)
        tables[name]=np.log((1-prob)/prob)-np.log((1-mu)/mu)
        tables[name][n==0]=0.
        print(name,'observed keys',int((n>0).sum()),'of',size)
    return tables


def evaluate(native,table,s,z,x,selected=None):
    s=np.ascontiguousarray(s,dtype=np.uint8)
    z,x=z.astype(np.uint8),x.astype(np.uint8)
    base=base_array(s,P)
    xhat=native.hard(s,base,1,10)[0]
    def score(pr):
        return flags((native.hard(s,pr,0,10)[0],xhat),z,x)
    out={'BP10':score(base),'A4':score(native.lookup(s,make_table(model_for('A4'),P)))}
    rows=[]
    best={}
    for name,idx in keys(s).items():
        for scale in (GRID if selected is None else [selected[name]]):
            f=score((base+scale*table[name][idx]).astype(np.float32))
            rows.append(dict(rule=name,scale=scale,failures=int(f.sum()),shots=len(s)))
            if name not in out or f.sum()<out[name].sum():
                out[name]=f
                best[name]=scale
    if selected is None:
        print('validation',best,{k:int(v.sum()) for k,v in out.items()})
        assert out['A4'].sum()==399 and out['BP10'].sum()==454
        write('control_validation.csv',rows)
        return best
    assert best==selected
    out['BP24']=flags(native.decode(s,base,base,24),z,x)
    return out


@torch.no_grad()
def full_models(native,s,z,x):
    torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out={'OSD':flags(decode_serial(serial(float(np.float32(P)),100),s),z,x)}
    for j in range(5):
        net=model_for('V6_'+str(j)).to(device)
        chunks=[]
        for k in range(0,len(s),512):
            sl=slice(k,k+512)
            v=priors(net,*inputs(s[sl],P,device))[0].contiguous().cpu().numpy()
            chunks.append(flags(native.decode(s[sl],v,v),z[sl],x[sl]))
        out['V6_'+str(j)]=np.concatenate(chunks)
    return out


def main():
    tables=fit()
    val=H.Split('val_p04',CODE)
    assert np.allclose(val.pv,P)
    native=Native()
    best=evaluate(native,tables,val.syn,val.ze,val.xe)
    draws=simulate(P,20000,SEED)
    masks=evaluate(native,tables,*draws,selected=best)
    masks.update(full_models(native,*draws))
    np.savez_compressed(DEST/'control_masks.npz',**masks)
    rows=[]
    for name,f in masks.items():
        wins=int((masks['A4']&~f).sum())
        losses=int((f&~masks['A4']).sum())
        p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
        row=dict(model=name,p=P,seed=SEED,n=len(f),scale=best.get(name,''),failures=int(f.sum()),
                 ler=f.mean(),wins_vs_A4=wins,losses_vs_A4=losses,unadjusted_exact_p=p)
        rows.append(row)
        print(name,int(f.sum()),wins,losses)
    write('control_test.csv',rows)
    diff=sum(masks['V6_'+str(j)].astype(int) for j in range(5))-5*masks['hist'].astype(int)
    weights,counts=np.unique(diff,return_counts=True)
    rep=np.random.default_rng(82204).multinomial(len(diff),counts/len(diff),size=20000)
    print('GNN mean minus histogram, pp',diff.mean()*20,
          np.quantile((rep@weights)*20/len(diff),[.025,.975]))


if __name__=='__main__':
    main()
