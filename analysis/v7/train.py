"""Controlled v7 training comparisons. Pilot does not inspect test streams or save weights."""
import argparse
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from dataclasses import dataclass,asdict
import json
from time import perf_counter
from decoders import *
from shift import save
from gnn_pipeline.loss_functions import focal_loss,coset_loss


@dataclass(frozen=True)
class Config:
    target: str='joint'
    two: bool=False
    split: bool=False
    z_only: bool=False
    reduced: bool=False


CONFIGS={
    'pre_shared': Config('pre'),
    'pre_z': Config('pre',z_only=True),
    'post_z': Config('post_z',z_only=True),
    'coset_z': Config('coset_z',z_only=True),
    'small_pre_z': Config('pre',z_only=True,reduced=True),
    'small_post_z': Config('post_z',z_only=True,reduced=True),
    'small_coset_z': Config('coset_z',z_only=True,reduced=True),
    'post_shared_zloss': Config('post_z'),
    'joint_shared': Config(),
    'joint_two': Config(two=True),
    'coset_two': Config('coset',two=True),
    'joint_two_split': Config(two=True,split=True),
    'joint_two_aux_x': Config('aux_x',two=True),
}


def network(cfg,seed,device):
    torch.manual_seed(seed)
    model=H.TannerGNN(node_feat_dim=4,hidden_dim=32,num_mp_layers=3,
                      dropout=0.,use_film=False,use_attention=False,
                      use_residual=True,use_layer_norm=True)
    if cfg.reduced:
        # Remove the unused edge type after initialization so retained weights
        # start identical to the full-graph arm for a fixed seed.
        for layer in model.mp_layers:
            layer.edge_mlps=layer.edge_mlps[:1]
    if cfg.two:
        # Start the two additive outputs at exactly the shared function.
        orig=model.readout[-1]
        double=torch.nn.Linear(orig.in_features,2)
        with torch.no_grad():
            double.weight.copy_(orig.weight.repeat(2,1))
            double.bias.copy_(orig.bias.repeat(2))
        model.readout[-1]=double
    return model.to(device)


def forward(model,cfg,s,p):
    return priors(model,s,p,cfg.two,cfg.split,cfg.z_only,cfg.reduced)


def objective(cfg,dec,s,pr,z,x,matrices):
    if cfg.target=='pre':
        return focal_loss(torch.sigmoid(-pr[0]),z)
    a=dec[0](s[:,:MX],pr[0],max_iter=10,fixed_steps=True)[0]
    if cfg.target=='post_z':
        return focal_loss(a,z)
    if cfg.target=='coset_z':
        hx,_,lx,_=matrices
        return coset_loss(a,z,s[:,:MX],hx,lx)
    b=dec[1](s[:,MX:],pr[1],max_iter=10,fixed_steps=True)[0]
    if cfg.target in ('joint','aux_x'):
        loss=focal_loss(a,z)+focal_loss(b,x)
        if cfg.target=='aux_x':
            loss=loss+focal_loss(torch.sigmoid(-pr[1]),x)
        return loss
    if cfg.target=='coset':
        hx,hz,lx,lz=matrices
        return coset_loss(a,z,s[:,:MX],hx,lx)+coset_loss(b,x,s[:,MX:],hz,lz)
    raise ValueError(cfg.target)


def data(device):
    train=[H.Split(k,CODE) for k in ('train_p02','train_p03')]
    fields=[np.concatenate([getattr(t,k) for t in train]) for k in ('syn','pv','ze','xe')]
    syn,p,z,x=[torch.as_tensor(a,device=device) for a in fields]
    return (syn,p[:,None],z,x),H.Split('val_p04',CODE)


@torch.no_grad()
def validate(model,cfg,dec,val,device,n):
    model.eval()
    failed=0
    for start in range(0,n,256):
        i=slice(start,min(start+256,n))
        s=torch.as_tensor(val.syn[i],device=device)
        p=torch.as_tensor(val.pv[i,None],device=device)
        hats=decision(dec,s,forward(model,cfg,s,p),10)
        failed+=int(flags(hats,val.ze[i],val.xe[i]).sum())
    return failed


def run(name,device,seed,train,val,full):
    cfg=CONFIGS[name]
    model=network(cfg,seed,device)
    opt=torch.optim.AdamW(model.parameters(),lr=H.LR,weight_decay=H.WEIGHT_DECAY)
    dec=decoders(device)
    mat=[torch.as_tensor(a,device=device,dtype=torch.float32) for a in CODE]
    rng=torch.Generator().manual_seed(seed)
    best=float('inf')
    steps=len(train[0])//H.BATCH
    assert steps*H.BATCH==len(train[0])
    epochs=H.EPOCHS if full else 1
    nval=val.shots if full else 512
    history=[]
    if full:
        path=ROOT/'runs/v7'/name/f'seed{seed}'
        path.mkdir(exist_ok=False,parents=True)
    for ep in range(epochs):
        model.train()
        perm=torch.randperm(len(train[0]),generator=rng).to(device).reshape(steps,H.BATCH)
        times=[]
        norms=[]
        x_active=0
        for ix in perm[:steps if full else 10]:
            sync(device)
            start=perf_counter()
            s,p,z,x=[t[ix] for t in train]
            opt.zero_grad(set_to_none=True)
            pr=forward(model,cfg,s,p)
            loss=objective(cfg,dec,s,pr,z,x,mat)
            loss.backward()
            if cfg.two:
                x_active+=int(model.readout[-1].weight.grad[1].count_nonzero().item()>0)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sync(device)
            times.append(perf_counter()-start)
            norms.append(norm.item())
            if not np.isfinite(loss.item()):
                raise ArithmeticError(name)
        assert max(norms)>0
        start=perf_counter()
        failures=validate(model,cfg,dec,val,device,nval)
        sync(device)
        vtime=perf_counter()-start
        if full:
            history.append(dict(epoch=ep+1,failures=failures,seconds=sum(times)+vtime,
                                x_active=x_active if cfg.two else None,
                                gradient_norm_mean=float(np.mean(norms))))
            # A0 and A1 have identical gradient updates. Keep the A1 epoch
            # sequence so A0 can select its own minimum from the same weights.
            if name=='pre_z':
                torch.save(model.state_dict(),path/f'epoch{ep+1:02d}.pt')
            if failures<best:
                best=failures
                torch.save(model.state_dict(),path/'best.pt')
            (path/'history.json').write_text(json.dumps(dict(config=asdict(cfg),seed=seed,history=history),indent=2))
            print(name,seed,ep+1,failures,flush=True)
        else:
            # Discard first two steps for cold startup. Scale validation independently.
            step=float(np.median(times[2:]))
            projected=H.EPOCHS*(steps*step+vtime*val.shots/nval)
            print(name,round(step,4),round(projected,1),flush=True)
            return dict(name=name,device=device,seed=seed,batches=len(times),batch_size=H.BATCH,
                        median_step_s=step,validation_shots=nval,validation_s=vtime,
                        estimate_20_epochs_s=projected,min_grad_norm=min(norms),max_grad_norm=max(norms),
                        active_x_weight_batches=x_active if cfg.two else '')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--full',choices=list(CONFIGS),help='Train one specific variant and save checkpoint')
    a=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train,val=data(a.device)
    if a.full:
        run(a.full,a.device,a.seed,train,val,True)
    else:
        save(f'train_pilot_{a.device}.csv',[run(k,a.device,a.seed,train,val,False) for k in CONFIGS])
