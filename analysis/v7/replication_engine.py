"""Generic fixed and first-syndrome-match evaluators for the three BB codes."""
from replicate_v7 import R,verify,SEEDS
from optuna_confirm import E,load,read,scale,write
from fast import H,BUILD,HERE,ptr,base_array,make_table
from decoders import BpOsdDecoder,SERIAL_MS_OSD
from codes.code_registry import get_code_params
from codes.codes_q import create_bivariate_bicycle_codes
from gnn_pipeline.decoding_failure import css_failures_from_errors
from types import SimpleNamespace
import ctypes as ct
import subprocess,os
import numpy as np
import torch

from replication_paths import CODES
P=.04
SHOTS=20000

def matrices(n):
    code,*_=create_bivariate_bicycle_codes(**get_code_params(CODES[n]))
    return tuple(np.asarray(getattr(code,k),dtype=np.uint8) for k in ('hx','hz','lx','lz'))

def samples(code,count,seed):
    raw=H.generate_code_capacity_data(*code,shots=count,p_base=P,eta=20,seed=seed)
    return tuple(raw[k].astype('uint8') for k in ['syndromes','z_errors','x_errors'])

def serial_pair(code):
    p=float(np.float32(P))
    return tuple(BpOsdDecoder(h,error_rate=p*r/21,**{**SERIAL_MS_OSD,'max_iter':100})
                 for h,r in zip(code[:2],(20,1)))

def osd(pair,s):
    n=s.shape[1]
    z=np.empty_like(s)
    x=np.empty_like(s)
    for j,row in enumerate(s):
        z[j]=pair[0].decode(row[:n//2])
        x[j]=pair[1].decode(row[n//2:])
    return z,x

def adjacency(h):
    assert (h.sum(1)==6).all() and (h.sum(0)==3).all() and h.shape[0]*2==h.shape[1]
    v=np.nonzero(h)[1].astype('i')
    return v,np.argsort(v,kind='stable').astype('i')

def build(n):
    assert n in CODES
    BUILD.mkdir(exist_ok=True,parents=True)
    lib=BUILD/(f'stop{n}'+('.dll' if os.name=='nt' else '.so'))
    if not lib.exists() or any(lib.stat().st_mtime<(HERE/f).stat().st_mtime for f in ('stop.cpp','flood.cpp','timed.cpp')):
        opts=['-static-libgcc','-static-libstdc++'] if os.name=='nt' else ['-fPIC']
        subprocess.run(['g++','-O3','-march=native','-ffp-contract=off',f'-DBB_LENGTH={n}',
                        '-shared',*opts,str(HERE/'stop.cpp'),'-o',str(lib)],check=True)
    return ct.CDLL(str(lib))

class Engine:
    def __init__(self,code):
        self.code=code
        self.n=code[0].shape[1]
        self.arrays=adjacency(code[0])+adjacency(code[1])
        self.adj=[ptr(a) for a in self.arrays]
        self.base=float(base_array(np.zeros(1),P)[0])
        self.dll=build(self.n)
        T,I=ct.c_void_p,ct.c_int
        head=[I]+[T]*5+[ct.c_float,T,T]
        self.dll.serve.argtypes=head+[I,I,T]
        self.dll.early.argtypes=head+[I,T,T]
        self.dll.table_prior.argtypes=[I]+[T]*5
        for f in (self.dll.serve,self.dll.early,self.dll.table_prior):
            f.restype=None

    def check(self,s,lut,v=None):
        if s.ndim!=2 or not len(s) or s.shape[1]!=self.n or s.dtype!=np.uint8 or not s.flags.c_contiguous or s.max()>1:
            raise ValueError('Expected contiguous binary uint8 syndrome rows')
        if lut is not None and (lut.shape!=(30856,) or lut.dtype!=np.float32 or not lut.flags.c_contiguous or v is not None):
            raise ValueError('Bad lookup table')
        if v is not None and (v.shape!=s.shape or v.dtype!=np.float32 or not v.flags.c_contiguous):
            raise ValueError('Bad prior')
    def lookup(self,s,lut):
        if lut is None:
            raise ValueError('Missing lookup table')
        self.check(s,lut)
        out=np.empty(s.shape,dtype='f')
        self.dll.table_prior(len(s),*self.adj[:2],ptr(s),ptr(lut),ptr(out))
        return out

    def run(self,s,k,early,lut=None,v=None):
        self.check(s,lut,v)
        if not 1<=k<=100: raise ValueError('invalid iteration cap')
        a=[len(s),*self.adj,ptr(s),self.base,ptr(lut),ptr(v)]
        result=np.empty((2,len(s),self.n),dtype='f')
        used=None
        if early:
            used=np.empty((2,len(s)),dtype='i')
            self.dll.early(*a,k,ptr(result),ptr(used))
        else:
            self.dll.serve(*a,0,k,ptr(result))
        hats=(torch.sigmoid(-torch.from_numpy(result))>.5).byte().numpy()
        return (hats[0],hats[1]),used

    def report(self,hats,z,x):
        return css_failures_from_errors(*hats,z,x,*self.code)

@torch.no_grad()
def graph_prior(net,h,s,device='cuda'):
    m,n=h.shape
    nt,edges,et=map(torch.from_numpy,H.build_tanner_graph(h,np.zeros((0,n),dtype=np.uint8)))
    assert nt.shape==(n+m,) and int(et.sum())==0
    net=net.to(device).eval()
    base=torch.tensor(np.float32(base_array(np.zeros(1),P)[0]),device=device)
    rows=[]
    cache={}
    step=18432//n
    for j in range(0,len(s),step):
        syn=torch.as_tensor(s[j:j+step,:m],dtype=torch.float32,device=device)
        b=len(syn)
        if b not in cache:
            nodes=nt.repeat(b).to(device)
            idx=edges[:,None,:]+torch.arange(b)[None,:,None]*(n+m)
            cache[b]=(nodes,idx.reshape(2,-1).to(device),et.repeat(b).to(device),
                      torch.nn.functional.one_hot(nodes,3).float())
        nodes,ei,types,onehot=cache[b]
        vals=torch.cat([base.expand(b,n),syn],1)
        features=torch.cat([vals.reshape(-1,1),onehot],1)
        q=SimpleNamespace(x=features,node_type=nodes,edge_index=ei,edge_type=types)
        rows.append((base+net(q).reshape(b,n)).cpu().numpy())
    net.cpu()
    return np.ascontiguousarray(np.vstack(rows))

@torch.no_grad()
def check_engine(n):
    code=matrices(n)
    engine=Engine(code)
    s,z,x=samples(code,67,104000+n)
    s[:2]=0
    tab=make_table(load(verify('fast',0)),P)
    v=engine.lookup(s,tab)
    assert np.max(np.abs(v-graph_prior(load(verify('fast',0)),code[0],s,'cpu')))<1e-5
    for values in (None,v,np.random.default_rng(n).normal(1,3,s.shape).astype('f')):
        caps=(1,6,15)
        for side,h in enumerate(code[:2]):
            syn=s[:,side*n//2:(side+1)*n//2]
            pr=base_array(s,P) if side or values is None else values
            mod=H.MinSumBPDecoder(h,max_iter=15,alpha=H.BP_ALPHA).eval()
            chosen=np.empty_like(s)
            at=np.full(len(s),-1,dtype=int)
            trivial=(syn.sum(1)==0)&(pr.min(1)>0)
            chosen[trivial]=0
            at[trivial]=0
            for step in range(1,16):
                out=mod(torch.tensor(syn,dtype=torch.float32),torch.from_numpy(pr),
                        max_iter=step,fixed_steps=True,return_llr=True)
                hard=out[1].byte().numpy()
                signs=(out[-1].numpy()<0).astype('uint8')
                first=((signs@h.T%2)==syn).all(1)&(at<0)
                chosen[first]=hard[first]
                at[first]=step
                if step in caps:
                    actual,used=engine.run(s,step,True,v=values)
                    fixed,_=engine.run(s,step,False,v=values)
                    np.testing.assert_array_equal(fixed[side],hard)
                    np.testing.assert_array_equal(used[side],np.where(at<0,step,at))
                    np.testing.assert_array_equal(actual[side],np.where((at<0)[:,None],hard,chosen))
        early,it=engine.run(s,15,True,v=values)
        for cnt in [1,7,8,9,18,51]:
            small,when=engine.run(s[:cnt],15,True,v=None if values is None else values[:cnt])
            np.testing.assert_array_equal(small,np.asarray(early)[:,:cnt])
            np.testing.assert_array_equal(when,it[:,:cnt])
    print('PyTorch, lane refill, fixed and early checks passed',n,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    for n in CODES:check_engine(n)
