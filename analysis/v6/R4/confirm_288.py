"""Fixed independent 10M-shot confirmation. Uses the unchanged common-p pair function."""
import followup as base
from benchmark import pilot as pilot_path, np, json, here, repo, time, ProcessPoolExecutor, get_context, paper
from pathlib import Path

NAME = '288_12_18'
FIRST = 51000000
N = 10000000
BATCH = 100
BLOCK = base.PARAMS['block_size']
DEST = here/'confirm_288'
CHECKS = (0, 499, 2001, 3999)
def manifest():
    previous=json.loads((base.root/'plan.json').read_text())
    assert previous==json.loads(json.dumps(base.manifest()))
    assert BLOCK==2500 and N%BLOCK==0 and (N//BLOCK)%BATCH==0
    all_old=[s for _,s in base.jobs()]
    prior=json.loads((repo/'results/tables_v2/oracle_mean.json').read_text())['cells']
    all_old.extend(s for cell in prior.values() for s in cell['data_seeds'])
    pilot=json.loads(pilot_path.read_text())
    all_old.extend(s for row in pilot['records'] for s in row['seeds'])
    def streams(seeds):
        return set(seeds) | {s+7777777 for s in seeds}
    fresh=streams(range(FIRST,FIRST+N//BLOCK))
    assert len(fresh)==2*(N//BLOCK) and fresh.isdisjoint(streams(all_old))
    assert base.PARAMS['p']==.04 and base.PARAMS['sigma']==1 and paper.ETA==20
    return dict(base.manifest(),plan={NAME:[FIRST,N]},confirmation_script=base.file_hash(Path(__file__)),
                benchmark_script=base.file_hash(Path(__file__).with_name('benchmark.py')),batch=BATCH,control_indices=CHECKS,
                primary='Independent 10M only for 288. Keep 50k on 72 and 200k on 144. Separate descriptive 13M pool.',
                excluded='Pilot, original v5 and first 3M on 288 excluded from primary 288 estimate.')
def filename(i):
    return DEST/f'block_{i:02}.npy'
def read(i):
    a=np.load(filename(i),allow_pickle=False)
    assert a.shape==(BATCH,2,BLOCK) and a.dtype==bool
    return a
def main():
    if not __debug__: raise RuntimeError('Assertions required')
    cfg=json.dumps(manifest(),indent=2)
    DEST.mkdir(exist_ok=True)
    path=DEST/'plan.json'
    if path.exists(): assert path.read_text()==cfg
    else: path.write_text(cfg)
    pending=[]
    for i in range(N//BLOCK//BATCH):
        if filename(i).exists(): read(i)
        else: pending.append(i)
    if not pending: return
    print('Planned',N,'remaining',len(pending)*BATCH*BLOCK,flush=True)
    t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=base.WORKERS,mp_context=get_context('spawn')) as pool:
        args=[(NAME,FIRST+i*BATCH+j) for i in pending for j in range(BATCH)]
        results=iter(pool.map(base.worker,args))
        for pos,i in enumerate(pending,1):
            arr=np.empty((BATCH,2,BLOCK),dtype=bool)
            for j in range(BATCH):
                name,seed,v=next(results)
                assert name==NAME and seed==FIRST+i*BATCH+j and v.dtype==bool and v.shape==(2,BLOCK)
                arr[j]=v
            tmp=filename(i).with_suffix('.tmp.npy')
            np.save(tmp,arr,allow_pickle=False)
            tmp.replace(filename(i))
            assert np.array_equal(arr,read(i))
            secs=time.perf_counter()-t
            rec=dict(shard=i,run_shots=pos*BATCH*BLOCK,seconds=round(secs,3),shots_per_second=round(pos*BATCH*BLOCK/secs),
                     sha256=base.file_hash(filename(i)))
            with (DEST/'timing.jsonl').open('a') as f: f.write(json.dumps(rec)+'\n')
            if pos%4==0 or pos==1 or pos==len(pending): print(rec['run_shots'],rec['seconds'],flush=True)
    print('Seconds incl shutdown',round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__': main()
