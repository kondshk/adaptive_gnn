"""Bounded validation-only neural architecture screen. No test streams."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from time import perf_counter
from pathlib import Path
import csv
import argparse
import numpy as np
import torch
from train import data, forward, CONFIGS, H, focal_loss, OUT, flags
from fast import Native, base_array, model_for, make_table
from decoders import inputs
from cpu_times import Server

DEST=OUT/'neural_screen'
CFG=CONFIGS['small_pre_z']
ARMS={'deep':(5,32,'focal'),'bce':(3,32,'bce'),'narrow':(3,16,'focal')}
P=.04
DEVICE='cuda'
SCALES=(0.,.25,.5,.75,1.,1.25,1.5,1.75,2.)
BUDGETS=(4,5,6,7,8,9,10)
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def network(name,device='cpu'):
    depth,width,_=ARMS[name]
    torch.manual_seed(0)
    model=H.TannerGNN(node_feat_dim=4,hidden_dim=width,num_mp_layers=depth,
                      dropout=0.,use_film=False,use_attention=False,
                      use_residual=True,use_layer_norm=True)
    for layer in model.mp_layers:
        layer.edge_mlps=layer.edge_mlps[:1]
    return model.to(device)

@torch.no_grad()
def predict(net,syn,device):
    net.eval()
    values=[]
    for k in range(0,len(syn),256):
        s,p=inputs(syn[k:k+256],P,device)
        values.append(forward(net,CFG,s,p)[0].cpu().numpy())
    return np.ascontiguousarray(np.vstack(values))

def scaled(v,g):
    base=base_array(v,P)
    return v if g==1 else base+np.float32(g)*(v-base)

def train(name,native,trainset,val,deadline):
    start=perf_counter()
    dest=DEST/name
    dest.mkdir(exist_ok=False,parents=True)
    net=network(name,DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=H.LR,weight_decay=H.WEIGHT_DECAY)
    rng=torch.Generator().manual_seed(0)
    syn=val.syn.astype('uint8')
    best=val.shots+1
    history=[]
    xhat=native.hard(syn,base_array(syn,P),1,10)[0]
    for ep in range(1,H.EPOCHS+1):
        net.train()
        t=perf_counter()
        for ix in torch.randperm(len(trainset[0]),generator=rng).to(DEVICE).reshape(-1,H.BATCH):
            if perf_counter()>deadline:
                raise TimeoutError('screen time cap reached')
            s,p,z,x=[a[ix] for a in trainset]
            opt.zero_grad(set_to_none=True)
            l=forward(net,CFG,s,p)[0]
            loss=(focal_loss(torch.sigmoid(-l),z) if ARMS[name][2]=='focal'
                  else torch.nn.functional.binary_cross_entropy_with_logits(-l,z))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        values=predict(net,syn,DEVICE)
        zhat=native.hard(syn,values,0,10)[0]
        fail=int(flags((zhat,xhat),val.ze,val.xe).sum())
        if fail<best:
            best=fail
            torch.save(net.state_dict(),dest/'best.pt')
        history.append(dict(epoch=ep,failures=fail,seconds=perf_counter()-t))
        write(dest/'history.csv',history)
        print(name,ep,fail,best,round(perf_counter()-start,1),flush=True)
        if ep==2 and perf_counter()+np.mean([r['seconds'] for r in history])*(H.EPOCHS-ep)>deadline:
            raise TimeoutError('projected run exceeds screen budget')

def load(name,device='cpu'):
    if name=='A4':
        return model_for(name).to(device)
    m=network(name)
    m.load_state_dict(torch.load(DEST/name/'best.pt',map_location='cpu',weights_only=True))
    return m.eval().to(device)

def screen(names,native,val):
    syn=val.syn.astype('uint8')
    base=base_array(syn,P)
    x={k:native.hard(syn,base,1,k)[0] for k in BUDGETS}
    def mask(v,k):
        return flags((native.hard(syn,v,0,k)[0],x[k]),val.ze,val.xe)
    ref=mask(base,10)
    assert ref.sum()==454
    rows=[]
    for name in names:
        net=load(name)
        direct=predict(net.to(DEVICE),syn,DEVICE)
        count=int(mask(direct,10).sum())
        if name=='A4':
            assert count==399
        else:
            with (DEST/name/'history.csv').open() as f:
                hist=list(csv.DictReader(f))
                assert len(hist)==20 and min(int(r['failures']) for r in hist)==count
        if len(net.mp_layers)==3:
            tab=make_table(net.cpu(),P)
            values=native.lookup(syn,tab)
            assert np.max(np.abs(direct-values))<1e-5
        else:
            values=direct
        for g in SCALES:
            if len(net.mp_layers)==3:
                # Use the exact deployment path, with the scale folded into the table.
                service=Server(P,scaled(tab,g))
            for k in BUDGETS:
                if len(net.mp_layers)==3:
                    fail=flags(service(syn,k,table=True),val.ze,val.xe)
                    assert np.array_equal(mask(scaled(values,g),k),fail)
                else:
                    fail=mask(scaled(values,g),k)
                rows.append(dict(model=name,steps=k,scale=g,n=len(syn),failures=int(fail.sum()),
                                 fixes_vs_bp10=int((ref&~fail).sum()),losses_vs_bp10=int((fail&~ref).sum())))
        print(name,'raw',count,'best per step',[(k,min((r['failures'],r['scale']) for r in rows
              if r['model']==name and r['steps']==k)) for k in BUDGETS],flush=True)
    write(DEST/'validation.csv',rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',nargs='+',choices=list(ARMS))
    parser.add_argument('--screen',nargs='+',choices=['A4',*ARMS])
    args=parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True,parents=True)
    deadline=perf_counter()+585
    trainset,val=data(DEVICE)
    assert np.allclose(val.pv,P) and val.shots==4000
    native=Native()
    for name in args.train or []:
        train(name,native,trainset,val,deadline)
    if args.screen:
        screen(args.screen,native,val)
