"""Check the A4 table index for regular (3,6) X-check graphs."""
from itertools import combinations_with_replacement
from math import comb
from types import SimpleNamespace
import numpy as np
import torch
from fast import H, make_table, model_for, write
from codes.code_registry import get_code_params
from codes.codes_q import create_bivariate_bicycle_codes


def index(types):
    a,b,c=np.sort(types.astype(np.int64),axis=-1).T
    return a+b*(b+1)//2+c*(c+1)*(c+2)//6


def kind(s,a,b,r):
    return s*comb(r+2,2)+a*(2*r+3-a)//2+b


def expansion():
    # Enumerate all unrooted histograms of five *other* data qubits.
    types=np.array([(s,a,b) for s in range(2) for a in range(6) for b in range(6-a)])
    assert np.array_equal(kind(*types.T,5),np.arange(42))
    triples=np.array(list(combinations_with_replacement(range(42),3)))
    s,a,b=types[triples].transpose(2,0,1)
    k=s.sum(1,keepdims=True)-s
    result=np.full(comb(44,3),-1)
    result[index(triples)]=index(kind(s,a+(k==0),b+(k==1),6))
    assert len(np.unique(result))==13244 and result.min()>=0 and result.max()<30856
    return result


@torch.no_grad()
def direct(net,h,s,p):
    m,n=h.shape
    b=len(s)
    nt,ei,et=map(torch.from_numpy,H.build_tanner_graph(h,np.zeros_like(h)))
    nt=nt[:n+m].repeat(b)
    ei=ei[:,et==0]
    edges=(ei[:,None,:]+torch.arange(b)[None,:,None]*(n+m)).reshape(2,-1)
    vals=torch.cat([torch.log((1-p)/p).expand(b,n),torch.from_numpy(s)],dim=1)
    x=torch.cat([vals.reshape(-1,1),torch.nn.functional.one_hot(nt,3).float()],dim=1)
    graph=SimpleNamespace(x=x,node_type=nt,edge_index=edges,edge_type=et[et==0].repeat(b))
    return (torch.log((1-p)/p)+net(graph).reshape(b,n)).numpy()


def lookup(h,s):
    m,n=h.shape
    assert (h.sum(0)==3).all() and (h.sum(1)==6).all()
    checks=h.T.nonzero()[1].reshape(n,3)
    data=h.nonzero()[1].reshape(m,6)
    w=s[:,checks].sum(2,dtype=np.int64)
    other=w[:,data]-s[:,:,None]
    a,b=(np.sum(other==i,axis=2) for i in [0,1])
    full=kind(s,a,b,6)[:,checks]
    bits=s[:,checks]
    k=w[:,:,None]-bits
    small=kind(bits,a[:,checks]-(k==0),b[:,checks]-(k==1),5)
    return [index(t.reshape(-1,3)).reshape(len(s),n) for t in (full,small)]


def main():
    expand=expansion()
    net=model_for('A4')
    dense=make_table(net,.04)
    compact=dense[expand]
    rows=[]
    for code in ['72_12_6','144_12_12','288_12_18']:
        css,_,_=create_bivariate_bicycle_codes(**get_code_params(code))
        h=np.asarray(css.hx,dtype=np.uint8)
        rng=np.random.default_rng(81000+h.shape[1])
        z=rng.integers(2,size=(128,h.shape[1]),dtype=np.uint8)
        z[:64]=rng.random(z[:64].shape)<.04*20/21
        s=(z@h.T)%2
        full,small=lookup(h,s)
        assert np.array_equal(full,expand[small])
        assert np.array_equal(dense[full],compact[small])
        ref=direct(net,h,s,torch.tensor(.04))
        error=np.max(np.abs(ref-compact[small]))
        assert error<1e-5
        rows.append(dict(code=code,syndromes=len(z),priors=ref.size,distinct_keys=len(np.unique(small)),
                         dense=len(dense),compact=len(compact),index_mismatches=0,max_abs_error=float(error)))
        print(rows[-1])
    write('lookup_bound.csv',rows)


if __name__=='__main__':
    main()
