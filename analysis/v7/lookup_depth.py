"""Syndrome state counts on regular BB graphs and the unfolded local tree."""
import sys,json
from math import comb
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from codes.codes_q import create_bivariate_bicycle_codes
from codes.code_registry import get_code_params
DEST=ROOT/'results/v7/depth_lookup'

def rank(a):
    rows=a.copy()
    i=0
    for j in range(rows.shape[1]):
        choices=np.flatnonzero(rows[i:,j])
        if not len(choices):
            continue
        r=choices[0]+i
        rows[[r,i]]=rows[[i,r]]
        sel=rows[:,j].astype(bool)
        sel[i]=False
        rows[sel]^=rows[i]
        i+=1
    return i

def unfolded(depth):
    # Edge away from the root excludes its parent. Repeated check
    # occurrences in the tree can be inconsistent on an actual graph.
    assert depth%2==1
    c=2
    for _ in range(depth//2):
        v=comb(c+1,2)
        c=2*comb(v+4,5)
    return comb(c+2,3)

def sizes(h):
    assert (h.sum(0)==3).all() and (h.sum(1)==6).all()
    s=h.copy()
    result=[]
    # Both column blocks are translation invariant. Check every column as well.
    for d in (1,3,5,7):
        supports=np.unique(s.T,axis=0)
        values=sorted({(int(col.sum()),rank(h[col.astype(bool)])) for col in supports})
        result.append(dict(depth=d,checks_and_rank=values))
        s=((h@((h.T@s)>0).astype('uint8'))>0).astype('uint8')
    return dict(x_rank=rank(h),levels=result)

if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    result={'unfolded':{d:unfolded(d) for d in [1,3,5]}}
    for code in ('72_12_6','144_12_12','288_12_18'):
        css,*_=create_bivariate_bicycle_codes(**get_code_params(code))
        result[code]=sizes(np.asarray(css.hx,dtype=np.uint8))
    print(result)
    (DEST/'bounds.json').write_text(json.dumps(result,indent=2)+'\n')
