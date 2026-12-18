"""Small absolute wall-time benchmark. Every timed call includes both components."""
import platform
import json
import time
import random
import ldpc
from decoders import *
from shift import save


def hardware():
    cpu=platform.processor()
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    return dict(cpu=cpu,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                system=platform.platform(),python=sys.version.split()[0],torch=torch.__version__,
                cuda=torch.version.cuda,ldpc=ldpc.__version__,threads=torch.get_num_threads())


def call(name,raw,dev,dec,model,pair,p):
    if name=='serial-OSD-100':
        return decode_serial(pair,raw)
    s,pv=inputs(raw,p,dev)
    m=model if name.startswith('GNN') else None
    return decision(dec,s,priors(m,s,pv),int(name.split('-')[-1]))


@torch.no_grad()
def check(dev,dec,model,pair,p):
    split='test_p04'
    data=H.Split(split,CODE)
    f=np.load(ROOT/'results/v6/R1'/f'{split}_traces.npz')
    eq=np.load(ROOT/'results/v6/R1'/f'{split}_equal_budget.npz')
    expected={'BP-10':f['bp10'],'BP-100':f['bp100'],'GNN-BP-10':f['gnn_bp10_s0'],
              'GNN-BP-100':(eq['s0_z']!=0)|(eq['s0_x']!=0),'serial-OSD-100':f['bposd']}
    for name,truth in expected.items():
        hats=call(name,data.syn[:256].astype('uint8'),dev,dec,model,pair,p)
        test=flags(hats,data.ze[:256],data.xe[:256])
        print(dev,name,'mismatches with stored flags',int((truth[:256]!=test).sum()),flush=True)
        np.testing.assert_array_equal(test,truth[:256])


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    meta=hardware()
    print(meta,flush=True)
    p=float(np.float32(.04))
    # CPU uint8 input to CPU uint8 output. Decoders and fixed graph cached.
    syn=H.Split('test_p04',CODE).syn.astype('uint8')
    pair=serial(p,100)
    rows=[]
    raw_times=[]
    for dev in (['cpu','cuda'] if meta['gpu'] else ['cpu']):
        model=load_gnn(0).to(dev).eval()
        dec=decoders(dev)
        check(dev,dec,model,pair,p)
        names=['BP-10','BP-15','BP-24','BP-100','GNN-BP-10','GNN-BP-100']
        if dev=='cpu':
            names+=['serial-OSD-100']
        for batch,reps in [(1,41),(64,15)]:
            order=random.Random(771)
            data=np.random.default_rng(739+batch).choice(len(syn),size=(reps+3,batch),replace=False)
            ts={name:[] for name in names}
            for j,ids in enumerate(data):
                raw=syn[ids]
                order.shuffle(names)
                for name in names:
                    sync(dev)
                    start=time.perf_counter_ns()
                    hats=call(name,raw,dev,dec,model,pair,p)
                    sync(dev)
                    sec=(time.perf_counter_ns()-start)*1e-9
                    if j>=3:
                        ts[name].append(sec)
                        raw_times.append(dict(device=dev,batch=batch,decoder=name,rep=j-3,seconds=sec))
            for name,key in sorted(ts.items()):
                q=np.percentile(key,[25,50,75])
                row=dict(device=dev,batch=batch,decoder=name,reps=reps,
                         median_batch_s=q[1],q25_batch_s=q[0],q75_batch_s=q[2],
                         median_per_shot_s=q[1]/batch,total_s=sum(key))
                rows.append(row)
                print(dev,batch,name,round(q[1],7),flush=True)
    save('timings.csv',rows)
    save('timings_raw.csv',raw_times)
    (OUT/'hardware.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    run()
