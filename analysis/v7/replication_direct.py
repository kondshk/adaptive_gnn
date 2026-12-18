"""Wall time from CPU syndromes to CPU hard corrections for direct CUDA inference."""
import numpy as np
from types import SimpleNamespace
from replication_engine import (CODES,Engine,R,E,P,SHOTS,matrices,samples,read,base_array,
                                H,torch,load,verify,graph_prior,scale)
from replication_timing import timed,aggregate
from replication_eval import classify
from replication_stats import write

class Direct:
    """Cache graph connectivity and constant features for a given batch size."""
    def __init__(self,net,h,strength):
        self.net=net.eval().cuda()
        self.m,self.n=h.shape
        self.strength=strength
        self.base=float(base_array(np.zeros(1),P)[0])
        nt,edges,et=map(torch.from_numpy,H.build_tanner_graph(h,np.zeros((0,self.n),dtype=np.uint8)))
        self.static={}
        for b in (1,64):
            nodes=nt.repeat(b).cuda()
            idx=edges[:,None,:]+torch.arange(b)[None,:,None]*(self.n+self.m)
            x=torch.cat([torch.full((len(nodes),1),self.base,device='cuda'),
                         torch.nn.functional.one_hot(nodes,3).float()],1)
            self.static[b]=SimpleNamespace(x=x,node_type=nodes,edge_index=idx.reshape(2,-1).cuda(),
                                            edge_type=et.repeat(b).cuda())
    def __call__(self,s):
        b=len(s)
        q=self.static[b]
        q.x[:,0].view(b,-1)[:,self.n:]=torch.as_tensor(s[:,:self.m],dtype=torch.float32,device='cuda')
        values=(self.base+self.net(q).reshape(b,self.n)).cpu().numpy()
        return scale(values,self.strength,P)

@torch.no_grad()
def run(n):
    folder=R/CODES[n]
    if (folder/'direct.csv').exists():
        raise FileExistsError('refusing to replace a completed run')
    code=matrices(n)
    engine=Engine(code)
    s,z,x=samples(code,SHOTS,read(folder/'data.json')['generator'])
    masks=dict(np.load(folder/'masks.npz'))
    g=read(E/'frozen.json')['winner']['scale']
    raw=[]
    checks=[]
    for seed in range(5):
        net=load(verify('winner',seed))
        ref=scale(graph_prior(net,code[0],s[:256]),g,P)
        direct=Direct(net,code[0],g)
        for b in (1,64):
            diff=np.abs(direct(s[:b])-ref[:b]).max()
            assert diff<1e-4
            got=engine.run(s[:b],10,False,v=direct(s[:b]))[0]
            a,c=classify(code,got,z[:b],x[:b])
            delta=int(np.count_nonzero((a|c)!=masks[f'fixed_deep{seed}_10'][:b]))
            checks.append(dict(seed=seed,batch=b,max_prior_diff=diff,flag_disagreements=delta))
        calls={'fixed_BP_10':lambda q:engine.run(q,10,False)[0],
               'fixed_deep_10':lambda q:engine.run(q,10,False,v=direct(q))[0]}
        timed(calls,s,seed,raw,small=True)
        print('direct',n,seed,flush=True)
    write(folder/'direct_checks.csv',checks)
    aggregate(raw,folder,'direct')

if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    for n in ([int(a) for a in sys.argv[1:]] or CODES):
        run(n)
