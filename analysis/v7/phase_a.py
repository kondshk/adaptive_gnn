"""Phase A, seed zero only. Model selection and all paired scores use val_p04.
Run 'shared' once A1 is complete, 'tail' after A1..A3 and 'report' after all arms.
"""
from train import (torch, np, ROOT, OUT, H, CODE, MX, N, CONFIGS, json, asdict,
                   network, decoders, data, forward, run, flags, focal_loss, coset_loss)
from decoders import bp
import argparse,csv,hashlib,shutil
from time import perf_counter
from gnn_pipeline.decoding_failure import component_failures

BASE=ROOT/'runs/v7'
DEST=OUT/'phase_a'
DEVICE='cuda'
SEED=0
PRIMARY=['pre_z','post_z','coset_z']


def runpath(name):
    return BASE/name/f'seed{SEED}'


def hist(name):
    h=json.loads((runpath(name)/'history.json').read_text())
    assert h['seed']==SEED
    assert all(h['config'].get(k,False)==v for k,v in asdict(CONFIGS[name]).items())
    assert [r['epoch'] for r in h['history']]==list(range(1,H.EPOCHS+1))
    return h['history']


def best(name):
    return min(hist(name),key=lambda r:r['failures'])


def choose():
    # Fixed tie order favors the simpler training objective.
    return min(PRIMARY,key=lambda name:best(name)['failures'])


def load(model,path):
    model.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True))
    model.eval()


def writecsv(name,rows):
    with (DEST/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def shared():
    # A0 has exactly the same minibatch updates as A1 and different validation.
    val=H.Split('val_p04',CODE)
    assert val.shots==4000
    cfg=CONFIGS['pre_shared']
    model=network(cfg,SEED,DEVICE)
    dec=decoders(DEVICE)
    _,base_x,_=score(val,dec,'plain',None)
    print('BP X component failures on validation',int(base_x.sum()),flush=True)
    records=[]
    for epoch in hist('pre_z'):
        start=perf_counter()
        ep=epoch['epoch']
        load(model,runpath('pre_z')/f'epoch{ep:02d}.pt')
        z,x,_=score(val,dec,'pre_shared',model)
        k=int((z|x).sum())
        # Validation may contain X failures even when a different split has none.
        assert int((z|base_x).sum())==epoch['failures'], (ep,int((z|base_x).sum()),epoch)
        records.append(dict(epoch=ep,failures=k,seconds=perf_counter()-start,x_active=None,
                            x_saved=int((~z & base_x & ~x).sum()),x_added=int((~z & ~base_x & x).sum())))
        print('A0',ep,k,'A1',epoch['failures'],flush=True)
    path=runpath('pre_shared')
    path.mkdir(parents=True,exist_ok=False)
    ep=min(records,key=lambda row:row['failures'])['epoch']
    shutil.copyfile(runpath('pre_z')/f'epoch{ep:02d}.pt',path/'best.pt')
    (path/'history.json').write_text(json.dumps(dict(seed=SEED,config=asdict(cfg),
        history=records,training_source='pre_z',seconds_scope='validation replay only'),indent=2))


def tail():
    source=choose()
    print('A4 objective selected from A1-A3:',source,flush=True)
    train,val=data(DEVICE)
    for name in ['small_'+source,'joint_two']:
        if (runpath(name)/'history.json').exists():
            hist(name) # A completed arm can be kept when restarting.
            continue
        run(name,DEVICE,SEED,train,val,True)


def component_flags(val,hats):
    hx,hz,lx,lz=CODE
    reports=[]
    for h,t,sy,pcm,logical in [(hats[0],val.ze,val.syn[:,:MX],hx,lx),
                              (hats[1],val.xe,val.syn[:,MX:],hz,lz)]:
        reports.append(component_failures(h,sy,pcm,logical,(t.astype(np.uint8)@logical.T)%2))
    z,x=[r.failure for r in reports]
    assert np.array_equal(z|x,flags(hats,val.ze,val.xe))
    return z,x,(reports[0]|reports[1]).syndrome_mismatch


@torch.no_grad()
def score(val,dec,name,model,diagnostics=None):
    parts=[]
    if diagnostics is not None:
        hx,_,lx,_=[torch.as_tensor(m,device=DEVICE,dtype=torch.float32) for m in CODE]
        diagnostics.update(pre_z_focal=0.,post_z_focal=0.,post_z_coset=0.,mean_abs_delta=0.,
                           mean_within_shot_delta_range=0.,mean_adjusted_z_llr=0.,
                           x_saturation=0.,z_saturation=0.)
    for start in range(0,val.shots,256):
        ix=slice(start,start+256)
        s=torch.as_tensor(val.syn[ix],device=DEVICE)
        pv=torch.as_tensor(val.pv[ix,None],device=DEVICE)
        if name=='plain':
            llr=torch.log((1-pv)/pv).expand(-1,N)
            pr=llr,llr
        else:
            pr=forward(model,CONFIGS[name],s,pv)
        rz,rx=bp(dec,s,pr,10)
        parts.append((rz[1].byte().cpu().numpy(),rx[1].byte().cpu().numpy()))
        if diagnostics is not None:
            z=torch.as_tensor(val.ze[ix],device=DEVICE)
            def add(key,value):
                diagnostics[key]+=value.item()*len(s)/val.shots
            add('pre_z_focal',focal_loss(torch.sigmoid(-pr[0]),z))
            add('post_z_focal',focal_loss(rz[0],z))
            add('post_z_coset',coset_loss(rz[0],z,s[:,:MX],hx,lx))
            add('mean_abs_delta',(pr[0]-torch.log((1-pv)/pv)).abs().mean())
            add('mean_within_shot_delta_range',(pr[0].amax(1)-pr[0].amin(1)).mean())
            add('mean_adjusted_z_llr',pr[0].mean())
            for label,t in [('x',rx[0]),('z',rz[0])]:
                add(label+'_saturation',((t<1e-7)|(t>1-1e-7)).float().mean())
    hats=tuple(np.concatenate(v) for v in zip(*parts))
    return component_flags(val,hats)


@torch.no_grad()
def report():
    DEST.mkdir(parents=True,exist_ok=True)
    val=H.Split('val_p04',CODE)
    assert val.shots==4000
    dec=decoders(DEVICE)
    names=['plain','pre_shared']+PRIMARY+['small_'+choose(),'joint_two']
    records,history,masks,metrics=[],[],{},[]
    for k,name in enumerate(names):
        arm='BP' if not k else f'A{k-1}'
        ep,npar,active,sha,model=0,0,'','',None
        if k:
            h=hist(name)
            ep=best(name)['epoch']
            if CONFIGS[name].two:
                active=sum(r['x_active'] for r in h)
            p=runpath(name)/'best.pt'
            sha=hashlib.sha256(p.read_bytes()).hexdigest()
            model=network(CONFIGS[name],SEED,DEVICE)
            load(model,p)
            npar=sum(t.numel() for t in model.parameters())
            for r in h:
                history.append(dict(arm=arm,epoch=r['epoch'],failures=r['failures'],
                                    x_active=r.get('x_active'),seconds=r['seconds']))
        aux=dict(arm=arm)
        z,x,mismatch=score(val,dec,name,model,aux)
        metrics.append(aux)
        fail=z|x
        if k:
            assert int(fail.sum())==best(name)['failures'],name
            if CONFIGS[name].z_only:
                np.testing.assert_array_equal(x,masks['BP_x'])
            shutil.copyfile(p,DEST/(arm+'_best.pt'))
        masks[arm]=fail
        masks[arm+'_x']=x
        masks[arm+'_z']=z
        masks[arm+'_mismatch']=mismatch
        row=dict(arm=arm,name=name,epoch=ep,failures=int(fail.sum()),shots=val.shots,
                 ler=float(fail.mean()),z_only=int((z&~x).sum()),x_only=int((x&~z).sum()),
                 both=int((z&x).sum()),syndrome_mismatch=int(mismatch.sum()),
                 logical_only=int((fail&~mismatch).sum()),parameters=npar,
                 x_weight_gradient_batches=active,sha256=sha)
        records.append(row)
        print(arm,name,ep,row['failures'],row['x_only'],row['both'],active,flush=True)
    pairs=[]
    for rec in records:
        arm=rec['arm']
        for refrow in records:
            ref=refrow['arm']
            if ref==arm:
                continue
            wins=int((masks[ref]&~masks[arm]).sum())
            losses=int((masks[arm]&~masks[ref]).sum())
            assert wins-losses==refrow['failures']-rec['failures']
            pairs.append(dict(arm=arm,reference=ref,wins=wins,losses=losses,net=wins-losses))
    np.savez_compressed(DEST/'val_p04.npz',**masks)
    writecsv('scores.csv',records)
    writecsv('paired.csv',pairs)
    writecsv('history.csv',history)
    writecsv('diagnostics.csv',metrics)
    inputs=[H.DATA_DIR/(name+'.npz') for name in ['train_p02','train_p03','val_p04']]
    (DEST/'protocol.json').write_text(json.dumps(dict(
        torch=torch.__version__,device=torch.cuda.get_device_name(0),seed=SEED,epochs=20,
        selection='First minimum on val_p04. A4 takes minimum over A1 to A3 with ties in order.',
        a4_source=choose(),configs={name:asdict(CONFIGS[name]) for name in names[1:]},
        input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}),
        indent=2)+'\n')


def audit():
    """Verify the committed archive without relying on ignored run folders."""
    def read(name):
        with (DEST/name).open() as stream:
            return list(csv.DictReader(stream))

    protocol=json.loads((DEST/'protocol.json').read_text())
    for name,sha in protocol['input_sha256'].items():
        assert hashlib.sha256((H.DATA_DIR/name).read_bytes()).hexdigest()==sha
    val=H.Split('val_p04',CODE)
    dec=decoders(DEVICE)
    saved=np.load(DEST/'val_p04.npz')
    rows=read('scores.csv')
    assert [r['arm'] for r in rows]==['BP','A0','A1','A2','A3','A4','A5']
    for row in rows:
        name,arm=row['name'],row['arm']
        model=None
        if arm!='BP':
            assert protocol['configs'][name]==asdict(CONFIGS[name])
            path=DEST/(arm+'_best.pt')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
            h=[r for r in read('history.csv') if r['arm']==arm]
            assert len(h)==20
            assert min(h,key=lambda r:int(r['failures']))['epoch']==row['epoch']
            model=network(CONFIGS[name],SEED,DEVICE)
            load(model,path)
        z,x,miss=score(val,dec,name,model)
        for key,arr in [('',z|x),('_z',z),('_x',x),('_mismatch',miss)]:
            np.testing.assert_array_equal(arr,saved[arm+key])
        assert int((z|x).sum())==int(row['failures'])
    pairs=read('paired.csv')
    assert len(pairs)==42
    for row in pairs:
        arm,ref=saved[row['arm']],saved[row['reference']]
        assert int(row['wins'])==int((ref&~arm).sum())
        assert int(row['losses'])==int((arm&~ref).sum())
    print('PASS archived checkpoints, input hashes, all validation masks and 42 pairs')


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['shared','tail','report','audit'])
    a=parser.parse_args()
    {'shared':shared,'tail':tail,'report':report,'audit':audit}[a.stage]()
