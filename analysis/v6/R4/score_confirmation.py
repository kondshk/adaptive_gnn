"""Verify and score the fixed 10M replication. Writes only to confirm_288/."""
from confirm_288 import (NAME, FIRST, N, BATCH, BLOCK, DEST, CHECKS, filename,
                         read, base, np, json, paper, manifest)
from analyze import summarize
from pathlib import Path
import csv
from decimal import Decimal
from hashlib import sha256
import math
import sys

def control():
    # Recompute four blocks via the original three-arm implementation,
    # using the same RNG keys and the original sample shape.
    for idx in CHECKS:
        name=DEST/f'reference_{idx}.npy'
        ref=paper._oracle_chunk((NAME,.04,1.,BLOCK,FIRST+idx,'mean'))
        pair=np.stack([ref['mean'],ref['oracle']])
        assert pair.shape==(2,BLOCK) and pair.dtype==bool
        if name.exists(): assert np.array_equal(np.load(name,allow_pickle=False),pair)
        else: np.save(name,pair,allow_pickle=False)
        print('Reproduced original-arm reference for index',idx,flush=True)

def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def check_stat(row):
    n=row['shots']
    assert sum(row[k] for k in ('mean_only','oracle_only','both_fail','both_correct'))==n
    assert row['mean_only']-row['oracle_only']==row['mean_failures']-row['oracle_failures']
    assert 0 < row['exact_mcnemar_p'] <= 1
    # Independent algebraic form of the Wilson score limits.
    for col in ('mean','oracle'):
        k=row[col+'_failures']
        z=1.96
        midpoint=(k+.5*z*z)/(n+z*z)
        margin=z*math.sqrt(k*(n-k)/n+.25*z*z)/(n+z*z)
        assert abs(row[col+'_lower']-(midpoint-margin))<1e-12
        assert abs(row[col+'_upper']-(midpoint+margin))<1e-12
    assert math.isclose(row['relative_reduction'],(row['mean_only']-row['oracle_only'])/row['mean_failures'])

def score():
    cfg=json.loads((DEST/'plan.json').read_text())
    assert cfg==json.loads(json.dumps(manifest()))
    logs=[json.loads(line) for line in (DEST/'timing.jsonl').read_text().splitlines()]
    hashes={e['shard']:e['sha256'] for e in logs}
    count=N//(BATCH*BLOCK)
    assert sorted(hashes)==list(range(count))
    assert len(list(DEST.glob('block_*.npy')))==count
    pair=np.empty((2,N),dtype=bool)
    totals=np.zeros(4,dtype=np.int64)
    for i in range(count):
        assert hashes[i]==base.file_hash(filename(i))
        arr=read(i)
        # Integer counts by joint outcome independent of summary code.
        totals+=np.bincount((2*arr[:,0,:]+arr[:,1,:]).ravel(),minlength=4)
        lo=i*BATCH*BLOCK
        pair[:,lo:lo+BATCH*BLOCK]=arr.transpose(1,0,2).reshape(2,-1)
    for index in CHECKS:
        original=np.load(DEST/f'reference_{index}.npy',allow_pickle=False)
        assert np.array_equal(original,pair[:,index*BLOCK:(index+1)*BLOCK])
    np.savez_compressed(DEST/'paired_outcomes.npz',mean=pair[0],oracle=pair[1])
    with np.load(DEST/'paired_outcomes.npz') as saved:
        for j,key in enumerate(('mean','oracle')): assert np.array_equal(pair[j],saved[key])
    prev=base.root/'paired_outcomes.npz'
    old=np.load(prev,allow_pickle=False)
    rows=[]
    for j,key in enumerate(('72_12_6','144_12_12')):
        rows.append(summarize(key,old[key+'_mean'],old[key+'_oracle'],910000+j))
    fresh=summarize(NAME,*pair,920001)
    assert tuple(totals)==tuple(fresh[k] for k in ('both_correct','oracle_only','mean_only','both_fail'))
    rows.append(fresh)
    previous=np.stack([old[NAME+'_mean'],old[NAME+'_oracle']])
    assert previous.shape==(2,3000000) and previous.sum(axis=1).tolist()==[898,53]
    prior=summarize(NAME,*previous,910002)
    combined=summarize(NAME,*np.concatenate((previous,pair),axis=1),920002)
    assert combined['shots']==13000000
    for k in ('mean_only','oracle_only','both_fail','both_correct'):
        assert prior[k]+fresh[k]==combined[k]
    for row in rows+[prior,combined]: check_stat(row)
    assert sum(r['shots'] for r in rows)==10250000
    # Provide exact p-values without silently recasting the original family.
    # The pooled 13M row is descriptive only. No test on this extra row.
    write_csv(DEST/'comparison.csv',rows)
    descriptive=[]
    for r in (prior,fresh,combined):
        descriptive.append({k:v for k,v in r.items() if k!='exact_mcnemar_p'})
    write_csv(DEST/'replication_and_pool.csv',descriptive)
    check=dict(confirmation_shots=N,blocks=N//BLOCK,shards=count,matched_reference_shots=len(CHECKS)*BLOCK,
               seed_range=[FIRST,FIRST+N//BLOCK-1],timing=logs[-1],joint_counts=totals.tolist(),
               joint_order=['neither','oracle only','mean only','both'],
               earlier_file_sha256=base.file_hash(prev),
               confirmation_sha256=base.file_hash(DEST/'paired_outcomes.npz'),
               summary_sha256=base.file_hash(DEST/'comparison.csv'),score_script_sha256=base.file_hash(Path(__file__)))
    (DEST/'validation.json').write_text(json.dumps(check,indent=2)+'\n')
    print('All checks passed.',check)
    for row in rows+[combined]:
        print(row['code'],row['shots'],row['mean_failures'],row['oracle_failures'],row['relative_reduction'])
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Use assertions')
    if sys.argv[1:]==['--control']: control()
    elif not sys.argv[1:]: score()
    else: raise SystemExit('Run --control first, then run with no arguments once all shards exist.')
