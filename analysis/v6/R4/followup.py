"""Fresh common-p experiment. Run with python -B followup.py. Fixed sample plan.
The archived and pilot shots are excluded. Each saved chunk can be resumed.
"""
from benchmark import pilot as pilot_path, paper, np, repo, here, version, time, json, platform, get_context, ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import math
import sys

PARAMS = dict(p=.04, sigma=1., eta=20., anchor='mean', cap=.5, block_size=2500)
# First seed, total number of fresh paired shots. One seed per block.
PLAN = {'288_12_18': (41000000,3000000),'144_12_12': (42000000,200000),'72_12_6': (43000000,50000)}
WORKERS = 12
root = here/'common_p'
def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()

def paired(name,seed,size):
    # Same sampling, split priors, and decoder as paper._oracle_chunk.
    # Omit only the third, unused, median-prior comparison.
    p=PARAMS['p']
    sigma=PARAMS['sigma']
    n=paper.code(name)[0].shape[1]
    rng=np.random.default_rng(seed+7_777_777)
    median=p*math.exp(-sigma**2/2)
    pq=np.minimum(median*np.exp(sigma*rng.standard_normal((size,n))),PARAMS['cap'])
    z,x=paper.sample(name,p,size,seed,qubit_rates=pq)
    mean_p=median*math.exp(sigma**2/2)
    a=paper.decode_all(name,z,x,paper.SERIAL_MS,True,p=mean_p).failure
    b=paper.decode_all(name,z,x,paper.SERIAL_MS,True,priors=pq,p=p).failure
    return np.stack([a,b])

def worker(job):
    name,seed=job
    arr=paired(name,seed,PARAMS['block_size'])
    return name,seed,arr

def path(name,seed):
    return root/'blocks'/f'{name}_{seed}.npy'

def read(name,seed):
    a=np.load(path(name,seed),allow_pickle=False)
    assert a.shape==(2,PARAMS['block_size']) and a.dtype==bool
    return a

def jobs():
    for name,(start,total) in PLAN.items():
        assert total%PARAMS['block_size']==0
        for seed in range(start,start+total//PARAMS['block_size']):
            yield name,seed

def manifest():
    sources=['audit_tables_v2.py','gnn_pipeline/decoding_failure.py','codes/code_registry.py','codes/codes_q.py','codes/utils.py']
    return dict(params=PARAMS,plan=PLAN,workers=WORKERS,decoder=dict(**paper.SERIAL_MS,osd=paper.OSD_CS10),
                source_hashes={s:file_hash(repo/s) for s in sources},runner=file_hash(Path(__file__)),
                packages={k:version(k) for k in ['numpy','scipy','ldpc']},python=platform.python_version(),
                rows=['mean','oracle'],field_seed_offset=7777777)
def main():
    if not __debug__: raise RuntimeError('Enable assertions')
    assert paper.ETA==PARAMS['eta'] and version('ldpc')=='2.4.1'
    (root/'blocks').mkdir(parents=True,exist_ok=True)
    cfg=root/'plan.json'
    config=json.dumps(manifest(),indent=2)
    if cfg.exists(): assert cfg.read_text()==config
    else: cfg.write_text(config)
    seeds=[s for _,s in jobs()]
    streams=lambda seq:set(seq)|{s+7777777 for s in seq}
    prev=json.loads((repo/'results/tables_v2/oracle_mean.json').read_text())['cells']
    old=[s for cell in prev.values() for s in cell['data_seeds']]
    pilot=json.loads(pilot_path.read_text())
    old.extend(s for row in pilot['records'] for s in row['seeds'])
    assert len(streams(seeds))==2*len(seeds) and not streams(seeds)&streams(old)
    todo=[]
    for name,seed in jobs():
        if path(name,seed).exists(): read(name,seed)
        else: todo.append((name,seed))
    if not todo: return
    t=time.perf_counter()
    print('Paired shots scheduled:',len(todo)*PARAMS['block_size'],flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn')) as pool:
        for i,(name,seed,arr) in enumerate(pool.map(worker,todo),1):
            filename=path(name,seed)
            assert arr.shape==(2,PARAMS['block_size']) and arr.dtype==bool
            tmp=filename.with_suffix('.tmp.npy')
            np.save(tmp,arr,allow_pickle=False)
            tmp.replace(filename)
            if i%100==0 or i==len(todo):
                seconds=time.perf_counter()-t
                record=dict(blocks_finished=i,blocks_scheduled=len(todo),seconds=round(seconds,2),
                            paired_shots_per_second=round(i*PARAMS['block_size']/seconds),argv=sys.argv)
                with (root/'timing.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
                print(record,flush=True)
    print('Completed',round(time.perf_counter()-t,2),'seconds including pool shutdown',flush=True)
if __name__=='__main__': main()
