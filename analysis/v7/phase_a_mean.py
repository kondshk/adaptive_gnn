"""Post hoc validation diagnostic. Hold the X decision fixed and flatten the Z prior."""
from phase_a import (torch,np,SEED,DEVICE,CONFIGS,DEST,network,load,H,CODE,
                     decoders,forward,MX,writecsv,csv)
from gnn_pipeline.decoding_failure import component_failures
from gnn_pipeline.loss_functions import focal_loss,coset_loss


@torch.no_grad()
def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    val=H.Split('val_p04',CODE)
    hx,_,lx,_=CODE
    mat=[torch.as_tensor(m,dtype=torch.float32,device=DEVICE) for m in (hx,lx)]
    saved=np.load(DEST/'val_p04.npz')
    dec=decoders(DEVICE)[0]
    with (DEST/'scores.csv').open() as f:
        rows=list(csv.DictReader(f))
    results=[]
    for row in rows:
        arm=row['arm']
        if arm=='BP':
            continue
        cfg=CONFIGS[row['name']]
        model=network(cfg,SEED,DEVICE)
        load(model,DEST/(arm+'_best.pt'))
        hats=[]
        focal=coset=0.
        positive=0
        for i in range(0,val.shots,256):
            ix=slice(i,i+256)
            s=torch.as_tensor(val.syn[ix],device=DEVICE)
            p=torch.as_tensor(val.pv[ix,None],device=DEVICE)
            z=torch.as_tensor(val.ze[ix],device=DEVICE)
            prior=forward(model,cfg,s,p)[0]
            mean=prior.mean(dim=1,keepdim=True)
            positive+=int((mean>0).sum())
            prob,hard,_=dec(s[:,:MX],mean.expand_as(prior),max_iter=10,fixed_steps=True)
            hats.append(hard.byte().cpu().numpy())
            focal+=focal_loss(prob,z).item()*len(s)/val.shots
            coset+=coset_loss(prob,z,s[:,:MX],*mat).item()*len(s)/val.shots
        zbad=component_failures(np.concatenate(hats),val.syn[:,:MX],hx,lx,
                                (val.ze.astype(np.uint8)@lx.T)%2).failure
        test=zbad|saved[arm+'_x']
        results.append(dict(arm=arm,positive_mean_shots=positive,original=int(saved[arm].sum()),
            flat=int(test.sum()),flat_z_disagreements_vs_bp=int((zbad^saved['BP_z']).sum()),
            original_wins=int((~saved[arm]&test).sum()),original_losses=int((saved[arm]&~test).sum()),
            flat_post_z_focal=focal,flat_post_z_coset=coset))
        print(arm,results[-1]['original'],results[-1]['flat'],results[-1]['flat_z_disagreements_vs_bp'],flush=True)
    writecsv('mean_control.csv',results)


if __name__=='__main__':
    main()
