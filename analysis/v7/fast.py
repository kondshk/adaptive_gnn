"""Compiled flooding BP and a local table for the fixed-rate A4 model."""
import ctypes as ct
import subprocess
import os
import sys
import csv
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from decoders import (CODE, HX, HZ, N, MX, ROOT, OUT, H, inputs, decoders,
                      priors, flags, simulate, serial, decode_serial, load_gnn)
from train import CONFIGS, network, forward

HERE=Path(__file__).resolve().parent
BUILD=ROOT/'runs/v7/native'
DEST=OUT/'phase_bc'
ARCH=OUT/'phase_a'
DEST.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
TYPES=56
SIZE=30856


def write(name,rows):
    with (DEST/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def model_for(key):
    if key.startswith('V6'):
        return load_gnn(int(key[-1])).eval()
    cfg=CONFIGS[{'A0':'pre_shared','A1':'pre_z','A4':'small_pre_z'}[key]]
    net=network(cfg,0,'cpu')
    path=ARCH/(key+'_best.pt')
    with (ARCH/'scores.csv').open() as f:
        expected=next(row['sha256'] for row in csv.DictReader(f) if row['arm']==key)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.eval()


def model_prior(net,syn,p,small=False):
    s,pv=inputs(syn,p,'cpu')
    return priors(net,s,pv,reduced=small)[0].contiguous().numpy()


def messages(layer,src,dst):
    return layer.edge_mlps[0](torch.cat([src,dst],-1))


def update(layer,own,summed):
    return layer.layer_norm(layer.gru(summed,own)+own)


def ordered_sum(x):
    out=x[:,0]
    for j in range(1,x.shape[1]):
        out=out+x[:,j]
    return out


@torch.no_grad()
def make_table(net,p):
    """Build 56 multiset types for round-two checks and 30,856 sorted triples.
    For uniform prior, a variable state in layers 1 and 2 depends solely on
    its incident syndrome weight. The layer-3 readout needs three check types.
    This evaluates the trained modules without fitting any lookup entries.
    """
    assert len(net.mp_layers)==3
    base,_,_,_,_,v3=prefix_states(net,p)
    values=(base+net.readout(v3).flatten()).contiguous().numpy()
    assert np.isfinite(values).all()
    return values


@torch.no_grad()
def prefix_states(net,p):
    """All third-round variable states, plus inputs for the third check update."""
    assert len(net.mp_layers)>=3 and all(len(layer.edge_mlps)==1 for layer in net.mp_layers)
    p=torch.tensor(p,dtype=torch.float32)
    base=torch.log((1-p)/p)
    first=net.input_proj(torch.tensor([[base,1,0,0],[0,0,1,0],[1,0,1,0]]))
    v0=first[:1]
    c0=first[1:]
    l1,l2,l3=net.mp_layers[:3]
    # Four possible variable weights. Check indices follow an arbitrary
    # canonical order. Compare with unsorted floating-point inference separately.
    bits=torch.tensor([[0]*(3-w)+[1]*w for w in range(4)])
    def to_v(layer,v,c):
        m=messages(layer,c[bits.flatten()],v.repeat_interleave(3,0))
        return update(layer,v,ordered_sum(m.view(4,3,-1)))
    v1=to_v(l1,v0.expand(4,-1),c0)
    c1=update(l1,c0,ordered_sum(messages(l1,v0.expand(2,-1),c0)[:,None,:].expand(-1,6,-1)))
    v2=to_v(l2,v1,c1)
    # For each check, incident variable weight = its bit + 0, 1 or 2.
    weights=torch.tensor([[s]*a+[s+1]*b+[s+2]*(6-a-b)
                          for s in range(2) for a in range(7) for b in range(7-a)])
    own=c1.repeat_interleave(28,0)
    m=messages(l2,v1[weights.flatten()],own.repeat_interleave(6,0))
    c2=update(l2,own,ordered_sum(m.view(TYPES,6,-1)))
    triples=torch.tensor([(a,b,c) for c in range(TYPES) for b in range(c+1) for a in range(b+1)])
    assert len(triples)==SIZE
    w=(triples>=28).sum(1)
    m=messages(l3,c2.repeat(4,1),v2.repeat_interleave(TYPES,0)).view(4,TYPES,-1)
    v3=update(l3,v2[w],ordered_sum(m[w[:,None],triples]))
    return base,weights,triples,v2,c2,v3


def edges(h):
    assert h.shape==(36,72) and (h.sum(0)==3).all() and (h.sum(1)==6).all()
    v=np.nonzero(h)[1].astype(np.int32)
    adj=np.argsort(v,kind='stable').astype(np.int32)
    return v,adj


def ptr(a):
    return a.ctypes.data if a is not None else None


def check_input(syn):
    if syn.ndim!=2 or syn.shape[1]!=72 or syn.dtype!=np.uint8 or not syn.flags.c_contiguous:
        raise ValueError('Expected contiguous uint8 syndrome array of shape (batch,72)')


class Native:
    def __init__(self):
        BUILD.mkdir(parents=True,exist_ok=True)
        cpp=HERE/'flood.cpp'
        lib=BUILD/('flood.dll' if os.name=='nt' else 'flood.so')
        if not lib.exists() or cpp.stat().st_mtime>lib.stat().st_mtime:
            opts=['-static-libgcc','-static-libstdc++'] if os.name=='nt' else ['-fPIC']
            subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-shared',*opts,
                            str(cpp),'-o',str(lib)],check=True)
        self.dll=ct.CDLL(str(lib))
        P=ct.c_void_p
        self.dll.flood.argtypes=[ct.c_int,P,P,P,P,ct.c_int,P,P]
        self.dll.flood.restype=None
        self.dll.table_prior.argtypes=[ct.c_int,P,P,P,P,P]
        self.dll.table_prior.restype=None
        self.maps=[edges(h) for h in (HX,HZ)]

    def lookup(self,syn,table):
        check_input(syn)
        if table.shape!=(SIZE,) or table.dtype!=np.float32 or not table.flags.c_contiguous:
            raise ValueError('Invalid table')
        if syn.max()>1:
            raise ValueError('Binary syndrome required')
        out=np.empty(syn.shape,np.float32)
        v,adj=self.maps[0]
        self.dll.table_prior(len(syn),ptr(v),ptr(adj),ptr(syn),ptr(table),ptr(out))
        return out

    def logits(self,syn,prior,side,steps,both=False):
        check_input(syn)
        if prior.shape!=syn.shape or prior.dtype!=np.float32 or not prior.flags.c_contiguous:
            raise ValueError('Invalid channel prior')
        if side not in (0,1) or steps<=0 or (both and steps<=10):
            raise ValueError('Invalid component or step count')
        v,adj=self.maps[side]
        out=np.empty_like(prior)
        ten=np.empty_like(out) if both else None
        self.dll.flood(len(syn),ptr(v),ptr(adj),ptr(syn)+36*side,ptr(prior),
                       steps,ptr(ten),ptr(out))
        return [ten,out] if both else [out]

    def hard(self,syn,prior,side,steps,both=False):
        return [(torch.sigmoid(-torch.from_numpy(x))>.5).byte().numpy()
                for x in self.logits(syn,prior,side,steps,both)]

    def decode(self,syn,zprior,xprior,steps=10):
        return (self.hard(syn,zprior,0,steps)[0],self.hard(syn,xprior,1,steps)[0])


def base_array(syn,p):
    a=np.float32(p)
    return np.full(syn.shape,np.log((1-a)/a),np.float32)


@torch.no_grad()
def check():
    native=Native()
    net=model_for('A4')
    dec=decoders('cpu')
    rows=[]
    for rate in (1,4,8):
        p=rate/100
        syn,z,x=simulate(p,257,78000+rate)
        p0=base_array(syn,p)
        ref=model_prior(net,syn,p,True)
        approx=native.lookup(syn,make_table(net,p))
        diff=np.abs(ref-approx)
        print(rate,'LUT error max,mean',diff.max(),diff.mean(),flush=True)
        assert diff.max()<1e-4
        s,pv=inputs(syn,p,'cpu')
        for label,prior in [('base',p0),('A4',ref),('wide',np.random.default_rng(rate).normal(0,8,p0.shape).astype('f'))]:
            for side in (0,1):
                fast=native.logits(syn,prior,side,100,True)
                for j,t in enumerate([10,100]):
                    # Test mixed vector and scalar tails, both matrices and both outputs.
                    target=dec[side](s[:,36*side:36*(side+1)],torch.from_numpy(prior),
                                      max_iter=t,fixed_steps=True,return_llr=True)[3].numpy()
                    np.testing.assert_array_equal(fast[j],target)
                    rows.append(dict(p=p,prior=label,side=side,steps=t,shots=len(syn),
                                     mismatched_logits=int((fast[j]!=target).sum()),
                                     max_table_error=float(diff.max()) if label=='A4' else ''))
    write('native_checks.csv',rows)
    print('Native and Torch logits match.')


if __name__=='__main__':
    check()
