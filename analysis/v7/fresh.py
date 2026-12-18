"""Predeclared fresh validation-independent comparison. Pilot uses disjoint data seeds."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
from fast import *
from gnn_pipeline.decoding_failure import component_failures


def score(hat,truth,h,l):
    residual=hat^truth.astype('uint8')
    return ((residual@np.vstack((h,l)).T)%2).any(axis=1)


def devprior(net,s,p,small):
    return priors(net,s,p,reduced=small)[0].contiguous().cpu().numpy()


@torch.no_grad()
def evaluate(rate,n,seed,models,native,device,batch):
    start=time.perf_counter()
    p=rate/100
    syn,z,x=simulate(p,n,seed)
    plain=base_array(syn,p)
    h1,h2,l1,l2=CODE
    f={}
    f['OSD']=flags(decode_serial(serial(float(np.float32(p)),100),syn),z,x)
    z0=native.hard(syn,plain,0,100,True)
    x0=native.hard(syn,plain,1,100,True)
    for i,t in enumerate([10,100]):
        f[f'BP{t}']=flags((z0[i],x0[i]),z,x)
    f['BP24']=flags(native.decode(syn,plain,plain,24),z,x)
    table=make_table(models['cpu'],p)
    lut=native.lookup(syn,table)
    hz=native.hard(syn,lut,0,10)[0]
    f['LUT']=flags((hz,x0[0]),z,x)
    data={}
    def put(key,a):
        data.setdefault(key,[]).append(a)
    err=0.
    disagree=0
    for lo in range(0,n,batch):
        ix=slice(lo,lo+batch)
        ss=syn[ix]
        s,pv=inputs(ss,p,device)
        for j in range(5):
            v=devprior(models[j],s,pv,False)
            zz=native.hard(ss,v,0,100,True)
            xx=native.hard(ss,v,1,100,True)
            for i,t in enumerate([10,100]):
                put(f'V6_{j}_{t}',score(zz[i],z[ix],h1,l1)|score(xx[i],x[ix],h2,l2))
        # A0 and A1 selected exactly the same epoch and GNN weights.
        a=devprior(models['A1'],s,pv,False)
        az=native.hard(ss,a,0,10)[0]
        ax=native.hard(ss,a,1,10)[0]
        small=devprior(models['A4'],s,pv,True)
        sz=native.hard(ss,small,0,10)[0]
        err=max(err,float(np.abs(lut[ix]-small).max()))
        disagree+=int((hz[ix]!=sz).any(1).sum())
        zx=score(az,z[ix],h1,l1)
        base_x=score(x0[0][ix],x[ix],h2,l2)
        put('A0',zx|score(ax,x[ix],h2,l2))
        put('A1',zx|base_x)
        put('A4',score(sz,z[ix],h1,l1)|base_x)
        put('base_x',base_x)
        put('shared_x',score(ax,x[ix],h2,l2))
        if lo==0:
            # Independent scorer, including syndrome mismatches.
            for key,hat in [('A0',(az,ax)),('A1',(az,x0[0][ix])),('A4',(sz,x0[0][ix]))]:
                np.testing.assert_array_equal(data[key][0],flags(hat,z[ix],x[ix]))
    f.update({k:np.concatenate(v) for k,v in data.items()})
    assert all(v.shape==(n,) and v.dtype==bool for v in f.values())
    assert err<1e-4
    return f,dict(p=p,n=n,seed=seed,device=device,batch=batch,seconds=time.perf_counter()-start,
                  max_prior_diff=err,hard_vector_diff=disagree,block_flag_diff=int((f['LUT']!=f['A4']).sum()),
                  **{key:int(val.sum()) for key,val in f.items()})


def run(full,device,batch):
    torch.use_deterministic_algorithms(True)
    native=Native()
    models={i:model_for(f'V6_{i}').to(device) for i in range(5)}
    a0,a1=model_for('A0'),model_for('A1')
    for k,w in a0.state_dict().items():
        assert torch.equal(w,a1.state_dict()[k])
    models.update(A1=a1.to(device),A4=model_for('A4').to(device),cpu=model_for('A4'))
    stats=[]
    for rate in (range(1,9) if full else (1,4,8)):
        n=20000 if full else 1024
        seed=(77000 if full else 79000)+rate
        path=DEST/f'fresh_{rate:02d}.npz'
        if full and path.exists():
            raise FileExistsError(path)
        f,row=evaluate(rate,n,seed,models,native,device,batch)
        stats.append(row)
        print(rate,'time',round(row['seconds'],3),'sec, LUT/graph flag differences',row['block_flag_diff'],flush=True)
        if full:
            np.savez_compressed(path,**f)
        write('fresh.csv' if full else 'pilot.csv',stats)
    print('estimate for 160k shots (s)',np.mean([r['seconds'] for r in stats])*160000/n,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--full',action='store_true')
    a.add_argument('--device',default='cuda')
    a.add_argument('--batch',type=int,default=512)
    args=a.parse_args()
    run(args.full,args.device,args.batch)
