"""Final fresh-run summary and compact package, kept separate from v5 and the timing pilot."""
from followup import paper, np, json, repo, here, root, PLAN, PARAMS, jobs, read, manifest
import csv, math
from decimal import Decimal

def summarize(name,a,b,seed):
    n=len(a)
    assert a.dtype==b.dtype==bool and a.shape==b.shape==(n,)
    both=int(np.count_nonzero(a & b))
    mean_only=int(np.count_nonzero(a & ~b))
    oracle_only=int(np.count_nonzero(~a & b))
    correct=n-both-mean_only-oracle_only
    ka,kb=int(a.sum()),int(b.sum())
    assert ka==both+mean_only and kb==both+oracle_only
    # A resampled shot carries BOTH original failure indicators. The 2x2
    # counts therefore suffice for the nonparametric paired bootstrap.
    rng=np.random.default_rng(seed)
    samples=rng.multinomial(n,np.array([both,mean_only,oracle_only,correct])/n,size=100000)
    left=samples[:,0]+samples[:,1]
    right=samples[:,0]+samples[:,2]
    assert np.all(left>0)
    low,high=np.quantile(1-right/left,[.025,.975])
    dlow,dhigh=np.quantile((left-right)/n,[.025,.975])
    ma,mb=paper.wilson(ka,n)
    oa,ob=paper.wilson(kb,n)
    # Sum one tail exactly before dividing. Double precision underflows
    # for very unequal discordant counts in the smallest code.
    d=mean_only+oracle_only
    numerator=2*sum(math.comb(d,i) for i in range(min(mean_only,oracle_only)+1))
    exact=min(Decimal(1),Decimal(numerator)/Decimal(2**d))
    return dict(code=name,shots=n,mean_failures=ka,oracle_failures=kb,
                mean_ler=ka/n,mean_lower=ma,mean_upper=mb,
                oracle_ler=kb/n,oracle_lower=oa,oracle_upper=ob,
                relative_reduction=1-kb/ka,relative_lower=low,relative_upper=high,
                absolute_difference=(ka-kb)/n,difference_lower=dlow,difference_upper=dhigh,
                mean_only=mean_only,oracle_only=oracle_only,both_fail=both,both_correct=correct,
                exact_mcnemar_p=exact,bootstrap_seed=seed)

def analyze():
    assert json.loads((root/'plan.json').read_text())==json.loads(json.dumps(manifest()))
    tests=json.loads((root/'checks.json').read_text())
    assert len(tests)==6
    for r in tests:
        assert np.array_equal(read(r['code'],r['seed']),np.load(root/('check_'+str(r['seed'])+'.npy')))
    rows=[]
    vectors={}
    for idx,name in enumerate(reversed(PLAN)):
        blocks=[read(code,s) for code,s in jobs() if code==name]
        a,b=np.concatenate(blocks,axis=1)
        assert len(a)==PLAN[name][1]
        vectors[name+'_mean']=a
        vectors[name+'_oracle']=b
        row=summarize(name,a,b,910000+idx)
        print(row)
        rows.append(row)
    # Exact two-sided tests on discordant pairs, Holm family of three new comparisons.
    last=0
    for rank,i in enumerate(sorted(range(len(rows)),key=lambda i: rows[i]['exact_mcnemar_p'])):
        r=rows[i]
        last=max(last,min(Decimal(1),r['exact_mcnemar_p']*(len(rows)-rank)))
        r['holm_p']=last
    np.savez_compressed(root/'paired_outcomes.npz',**vectors)
    with np.load(root/'paired_outcomes.npz') as saved:
        assert all(np.array_equal(saved[k],v) for k,v in vectors.items())
    with (root/'results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Use assertions')
    analyze()
