"""One local GPU. Tune on val_p04 only. SQLite journal and per-trial artifacts."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import json,sys,time,hashlib,math,argparse
import numpy as np
import torch
from neural_screen import CFG, data, forward, H, predict, scaled, write, flags, focal_loss, Native, Server, make_table, base_array
from fast import CODE, ROOT, OUT, model_prior
from benchmark import hardware


D=Path(os.environ.get('BB_STUDY_DIR') or OUT/'optuna_v1').resolve()
WORK=D/'journal'
P=.04
SEED=91403
STEPS=tuple(range(4,16))
SCALES=(.5,.625,.75,.875,1.,1.125,1.25,1.375,1.5)
TRIALS=48

def init():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('Study requires CUDA')

def store(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def network(c,seed=0):
    torch.manual_seed(seed)
    model=H.TannerGNN(node_feat_dim=4,hidden_dim=c['width'],num_mp_layers=c['depth'],
          dropout=0.,use_film=False,use_attention=False,use_residual=True,use_layer_norm=True)
    for layer in model.mp_layers:
        layer.edge_mlps=layer.edge_mlps[:1]
    return model

def load(folder):
    cfg=json.loads((folder/'params.json').read_text())
    net=network(cfg)
    net.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    return net.eval()

def syndrome_words(e,h,l):
    columns=np.vstack([h,l]).astype(np.uint64)
    assert columns.shape[0]<64
    basis=(np.uint64(1)<<np.arange(len(columns),dtype=np.uint64))@columns
    return basis,np.bitwise_xor.reduce(np.where(e,basis,0),axis=1)

class Validation:
    def __init__(self,val):
        self.bp=Native()
        self.s=np.ascontiguousarray(val.syn,dtype=np.uint8)
        self.pr=base_array(self.s,P)
        self.val=val
        assert val.shots==4000 and np.allclose(val.pv,P)
        hx,hz,lx,lz=CODE
        self.z=syndrome_words(val.ze,hx,lx)
        x=syndrome_words(val.xe,hz,lz)
        self.xbad={}
        for k in STEPS:
            xhat=self.bp.hard(self.s,self.pr,1,k)[0]
            self.xbad[k]=self.bad(xhat,x)
            if k in (4,10,15):
                zhat=self.bp.hard(self.s,self.pr,0,k)[0]
                assert np.array_equal(self.bad(zhat,self.z)|self.xbad[k],flags((zhat,xhat),val.ze,val.xe))
        assert self.score(self.pr,10)==454

    @staticmethod
    def bad(hat,pack):
        basis,actual=pack
        return np.bitwise_xor.reduce(np.where(hat,basis,0),axis=1)!=actual

    def score(self,prior,k):
        zhat=self.bp.hard(self.s,prior,0,k)[0]
        return int((self.bad(zhat,self.z)|self.xbad[k]).sum())

    def grid(self,folder):
        net=load(folder)
        if len(net.mp_layers)==3:
            raw=self.bp.lookup(self.s,make_table(net,P))
        else:
            raw=predict(net.cuda(),self.s,'cuda')
        rows=[]
        for g in SCALES:
            v=scaled(raw,g)
            for k in STEPS:
                rows.append(dict(scale=g,steps=k,failures=self.score(v,k)))
        write(folder/'grid.csv',rows)
        best=min(rows,key=lambda r:(r['failures'],r['steps'],abs(1-r['scale']),r['scale']))
        ref=flags(self.bp.decode(self.s,scaled(raw,best['scale']),self.pr,best['steps']),self.val.ze,self.val.xe)
        assert int(ref.sum())==best['failures']
        return best

def train(c,folder,seed,sets,valid,trial=None):
    t0=time.perf_counter()
    folder.mkdir(parents=True,exist_ok=False)
    store(folder/'params.json',c)
    model=network(c,seed).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['decay'])
    rng=torch.Generator().manual_seed(seed)
    history=[]
    best=4001
    pruned=False
    for ep in range(1,21):
        t=time.perf_counter()
        model.train()
        for ix in torch.randperm(len(sets[0]),generator=rng).to('cuda').reshape(-1,H.BATCH):
            s,p,z,x=[a[ix] for a in sets]
            opt.zero_grad(set_to_none=True)
            v=forward(model,CFG,s,p)[0]
            loss=(torch.nn.functional.binary_cross_entropy_with_logits(-v,z) if c['loss']=='bce'
                  else focal_loss(torch.sigmoid(-v),z,gamma=c['gamma']))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        raw=predict(model,valid.s,'cuda')
        failures=valid.score(raw,10)
        if failures<best:
            best=failures
            torch.save(model.state_dict(),folder/'best.pt')
        history.append(dict(epoch=ep,failures=failures,seconds=time.perf_counter()-t))
        write(folder/'history.csv',history)
        if trial is not None:
            trial.report(best,ep)
            if ep in [8,14] and trial.should_prune():
                pruned=True
                break
    return dict(seed=seed,parameters=sum(p.numel() for p in model.parameters()),epochs=ep,
                best_epoch=next(r['epoch'] for r in history if r['failures']==best),bp10_raw=best,
                train_validation_s=time.perf_counter()-t0,pruned=pruned)

@torch.no_grad()
def probe(folder,syn,g,k):
    net=load(folder)
    table=len(net.mp_layers)==3
    t=time.perf_counter()
    lut=scaled(make_table(net,P),g) if table else np.zeros(30856,np.float32)
    setup=time.perf_counter()-t if table else 0.
    srv=Server(P,lut)
    stats=dict(implementation='table' if table else 'direct',setup_s=setup)
    for b,r in [(1,31),(64,9)]:
        xs=[]
        for j in range(r+3):
            s=syn[j*b:(j+1)*b]
            t=time.perf_counter()
            if table:
                srv(s,k,table=True)
            else:
                srv(s,k,values=scaled(model_prior(net,s,P,True),g))
            xs.append(time.perf_counter()-t)
        stats[f'cpu_{b}_s']=float(np.median(xs[3:]))
    return stats

def objective(trial,sets,valid):
    c=dict(depth=trial.suggest_categorical('depth',[3,5,7]),
           width=trial.suggest_categorical('width',[8,16,32,64]),
           loss=trial.suggest_categorical('loss',['focal','bce']),
           lr=trial.suggest_float('lr',1e-4,1e-2,log=True),
           decay=trial.suggest_float('decay',1e-6,1e-3,log=True))
    if c['loss']=='focal':
        c['gamma']=trial.suggest_float('gamma',0.,4.)
    folder=D/f't{trial.number:03d}'
    print('START',trial.number,c,flush=True)
    start=time.perf_counter()
    stats=train(c,folder,0,sets,valid,trial)
    if stats['pruned']:
        choice=dict(scale=1.,steps=10,failures=stats['bp10_raw'])
    else:
        choice=valid.grid(folder)
    stats.update(choice)
    stats.update(probe(folder,valid.s,choice['scale'],choice['steps']))
    stats.update(seconds=time.perf_counter()-start,sha256=hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest())
    store(folder/'result.json',stats)
    for key,value in stats.items():
        trial.set_user_attr(key,value)
    print('FINISH',trial.number,stats,flush=True)
    if stats['pruned']:
        import optuna
        raise optuna.TrialPruned()
    return choice['failures']/4000

def main():
    import optuna
    if D == (OUT/'optuna_v1').resolve():
        raise ValueError("Choose a new BB_STUDY_DIR for the search")
    init()
    D.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True)
    sets,val=data('cuda')
    valid=Validation(val)
    study=optuna.create_study(study_name='bb72-ler-v1',storage='sqlite:///'+(WORK/'study.db').as_posix(),
          direction='minimize',load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=SEED,n_startup_trials=12),
          pruner=optuna.pruners.PercentilePruner(75,n_startup_trials=10,n_warmup_steps=7))
    if not study.trials:
        store(D/'environment.json',dict(**hardware(),optuna=optuna.__version__,seed=SEED,
              train_seed=0,shots=4000,rate=P,scales=SCALES,steps=STEPS,trials=TRIALS))
        for d,w,l in [(5,32,'focal'),(3,16,'focal'),(7,32,'focal'),(3,32,'bce'),(5,16,'bce'),
                      (7,16,'bce'),(3,8,'focal'),(5,64,'bce'),(7,8,'focal'),(3,64,'bce')]:
            config=dict(depth=d,width=w,loss=l,lr=.002,decay=.0001)
            if l=='focal':
                config['gamma']=2.
            study.enqueue_trial(config)
    n=sum(t.state.name!='WAITING' for t in study.trials)
    study.optimize(lambda trial:objective(trial,sets,valid),n_trials=max(0,TRIALS-n),timeout=4750,
                   catch=(torch.cuda.OutOfMemoryError,),gc_after_trial=True)
    print('DONE',study.best_trial.number,study.best_value,flush=True)

if __name__=='__main__':
    main()
