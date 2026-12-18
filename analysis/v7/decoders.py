"""Shared v7 inference routines. No write access to manuscript or previous results."""
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import sys
import numpy as np
import torch
from ldpc import BpOsdDecoder
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import audit_headline_v2 as H
from audit_failure_sets import SERIAL_MS_OSD, load_gnn
from gnn_pipeline.decoding_failure import css_failures_from_errors

OUT = ROOT/'results/v7'
OUT.mkdir(exist_ok=True,parents=True)
CODE=H.build_code()
HX,HZ,LX,LZ=CODE
MX,N=HX.shape
NT,EI,ET=map(torch.from_numpy,H.build_tanner_graph(HX,HZ))


def simulate(p,n,seed):
    r=H.generate_code_capacity_data(*CODE,shots=n,p_base=p,eta=H.ETA,seed=seed)
    return r['syndromes'].astype('uint8'),r['z_errors'],r['x_errors']


def flags(hats, z, x):
    return css_failures_from_errors(*hats,z,x,*CODE).failure


def serial(p,cap):
    cfg={**SERIAL_MS_OSD,'max_iter':int(cap)}
    return (BpOsdDecoder(HX,error_rate=p*H.ETA/(1+H.ETA),**cfg),
            BpOsdDecoder(HZ,error_rate=p/(1+H.ETA),**cfg))


def decode_serial(pair,syn):
    z=np.empty((len(syn),N),np.uint8)
    x=np.empty_like(z)
    for i,s in enumerate(syn):
        z[i]=pair[0].decode(s[:MX])
        x[i]=pair[1].decode(s[MX:])
    return z,x


@lru_cache(maxsize=32)
def topology(batch,device,reduced=False):
    nt,ei,et=NT,EI,ET
    if reduced:
        # Preserve data and X-check numbering. Only Z-check nodes are at the end.
        nt,ei,et=NT[:N+MX],EI[:,ET==0],ET[ET==0]
        assert int(ei.max())<len(nt) and int(ei.size(1))==2*int(HX.sum())
    idx=ei.unsqueeze(1) + torch.arange(batch).view(1,batch,1)*len(nt)
    nodes=nt.repeat(batch).to(device)
    base=torch.nn.functional.one_hot(nodes,num_classes=3).float()
    return nodes,idx.reshape(2,-1).to(device),et.repeat(batch).to(device),base


def graph(s,llr,reduced=False):
    # Same node order and features as Harness.graphs, with fixed connectivity cached.
    nt,ei,et,base=topology(len(s),s.device,reduced)
    if reduced:
        s=s[:,:MX]
    vals=torch.cat([llr.expand(-1,N),s],dim=1)
    features=torch.cat([vals.reshape(-1,1),base],dim=1)
    return SimpleNamespace(x=features,node_type=nt,edge_index=ei,edge_type=et)


def decoders(device):
    return [H.MinSumBPDecoder(h,max_iter=100,alpha=H.BP_ALPHA).to(device).eval()
            for h in (HX,HZ)]


def llr(p):
    return torch.log((1-p)/p)


def priors(model,s,p,two=False,split=False,z_only=False,reduced=False):
    base=llr(p)
    z0,x0=(llr(p*(H.ETA/(1+H.ETA))),llr(p/(1+H.ETA))) if split else (base,base)
    if model is None:
        return z0.expand(-1,N),x0.expand(-1,N)
    # Hold the GNN input fixed at nominal p when testing split BP priors.
    d=model(graph(s,base,reduced)).reshape(len(s),N,-1)
    dz=d[:,:,0]
    dx=d[:,:,1] if two else dz
    return z0+dz, x0.expand(-1,N) if z_only else x0+dx


def bp(dec,s,pr,it):
    return tuple(module(syn,channel,max_iter=it,fixed_steps=True) for module,syn,channel in
                 zip(dec,(s[:,:MX],s[:,MX:]),pr))


def decision(dec,s,pr,it):
    return tuple(result[1].byte().cpu().numpy() for result in bp(dec,s,pr,it))


def inputs(syn,p,device):
    return (torch.as_tensor(syn,device=device,dtype=torch.float32),
            torch.full((len(syn),1),float(p),device=device,dtype=torch.float32))


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()
