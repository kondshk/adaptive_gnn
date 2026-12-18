"""Post hoc controls for the five-seed replication. No refitting."""
import numpy as np
from replication_engine import CODES,Engine,R,E,P,SHOTS,matrices,samples,read,base_array
from replication_eval import classify
from replication_stats import group,write,pair,rows

def audit(n):
    code=matrices(n)
    eng=Engine(code)
    if n==72:
        old=np.load(E/'outcomes_04.npz')
        sy,z,x=samples(code,SHOTS,95004)
        for k in [6,10,15,24,100]:
            bad,wrong=classify(code,eng.run(sy,k,False)[0],z,x)
            np.testing.assert_array_equal(bad|wrong,old[f'BP{k}'])
        print('Archived BP outcomes replicated',flush=True)
    path=R/CODES[n]
    d=dict(np.load(path/'masks.npz'))
    assert all(int(a['vectors_different'])==0 for a in rows(path/'agreement.csv'))
    if n==72:
        for key,v in np.load(path/'deep_cache.npz').items():
            print(key,'disagreements',int((v!=d[key]).sum()))
    s,z,x=samples(code,SHOTS,read(path/'data.json')['generator'])
    # Override X base LLR only. A constant array supplies the Z base LLR.
    eng.base=float(base_array(np.zeros(1),P/21)[0])
    v=base_array(s,P*20/21)
    rng=np.random.default_rng(109000+n)
    stats=[]
    flows=[]
    split={}
    for early in (False,True):
        policy='early' if early else 'fixed'
        for k in (10,100):
            ref=f'{policy}_BP_{k}'
            alt=f'{policy}_split_{k}'
            hats,_=eng.run(s,k,early,v=v)
            mis,wrong=classify(code,hats,z,x)
            split[alt]=mis|wrong
            split[alt+'_mismatch']=mis
            tests=[ref,f'{policy}_deep_{k}']
            if k==10:tests.append(f'{policy}_fast_6')
            for model in tests:
                keys=group(d,model)
                a=np.stack([d[key] for key in keys])
                result=pair(a,split[alt][None,:],rng)
                stats.append(dict(code=n,model=model,ref=alt,**result))
                # 0 success, 1 syndrome mismatch, 2 matching syndrome with logical error.
                prev=2*d[ref].astype(int)-d[ref+'_mismatch']
                after=2*a.astype(int)-np.stack([d[key+'_mismatch'] for key in keys])
                counts=np.stack([np.bincount(3*prev+row,minlength=9) for row in after])
                assert (counts.sum(1)==SHOTS).all()
                for j,key in enumerate(keys):
                    flows.append(dict(code=n,ref=ref,model=key,**{f'n{i//3}{i%3}':v for i,v in enumerate(counts[j])}))
            print(n,ref,'common / split',d[ref].sum(),split[alt].sum(),flush=True)
    write(path/'transitions.csv',flows)
    write(path/'split.csv',stats)
    np.savez_compressed(path/'split.npz',**split)

if __name__=='__main__':
    for n in CODES:audit(n)
