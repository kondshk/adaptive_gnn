"""Rebuild v6-specific LaTeX rows and paired intervals from stored outcomes."""
from pathlib import Path
import csv
import json
import hashlib
import sys
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'results'
V6 = DATA / 'v6'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'R4'))
from analyze import summarize

def rows(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def interval(x):
    return np.quantile(x, [.025, .975], axis=0)

def clustered():
    """Each bootstrap replicate carries all decoder outcomes for the same units."""
    d = json.loads((DATA/'drift/drift.json').read_text())
    for seed in d['seeds']:
        hist = json.loads((DATA/f'drift/estimator_seed{seed}_history.json').read_text())
        assert min(hist['history'], key=lambda r:r['val_mse'])['epoch'] == hist['best_epoch']
    drift = []
    with np.load(DATA/'drift/drift_failures.npz') as f:
        for i,v in enumerate(d['vols']):
            names = ['oracle','stale','mean','empir'] + [f'gnn_s{s}' for s in d['seeds']]
            raw = np.stack([f[f'vol{v}_{k}'].reshape(20,2500).mean(1) for k in names], axis=1)
            rates = np.column_stack([raw[:,:4],raw[:,4:].mean(1)])
            idx = np.random.default_rng(6100+i).integers(20, size=(100000,20))
            samples = rates[idx].mean(1)
            drift.append((rates.mean(0), *interval(samples)))
            diff = samples[:,4]-samples[:,3]
            print(v, 'GNN minus empirical', rates[:,4].mean()-rates[:,3].mean(), interval(diff), 'seeds',raw[:,4:].mean(0))
    f = np.load(DATA/'circuit_v2/oracle_v4_p010_p0.01_failures.npz')
    a,b = f['mean'],f['oracle']
    assert (a.sum(),b.sum(),(a&~b).sum(),(~a&b).sum()) == (269,120,177,28)
    rates = np.stack([k.reshape(40,500).mean(1) for k in [a,b]], axis=1)
    assert (rates[:,0]>rates[:,1]).sum()==38 and not (rates[:,0]==rates[:,1]).any()
    idx = np.random.default_rng(6200).integers(40,size=(100000,40))
    samples = rates[idx].mean(1)
    print('Circuit sign', binomtest(38,40).pvalue, 'reduction CI',interval(1-samples[:,1]/samples[:,0]))
    print('LERs',rates.mean(0),interval(samples))
    return np.array(d['vols']),np.array(drift),np.array([rates.mean(0), *interval(samples)])

def oracle_rows():
    r4 = V6/'R4'
    old = np.load(r4/'common_p/paired_outcomes.npz')
    new = np.load(r4/'confirm_288/paired_outcomes.npz')
    result = []
    for i,r in enumerate(rows(r4/'confirm_288/comparison.csv')):
        code = r['code']
        a,b = [(old[code+'_'+key] if i < 2 else new[key]) for key in ('mean','oracle')]
        rec = summarize(code,a,b, [910000,910001,920001][i])
        for k,val in rec.items():
            if k=='code':
                assert val==r[k]
            elif k=='exact_mcnemar_p':
                assert str(val)==r[k]
            else:
                assert np.isclose(float(r[k]),val,rtol=1e-12,atol=0),k
        assert len(a)==[50000,200000,10000000][i]
        def estimate(key):
            y,lo,hi=[rec[key+'_'+k] for k in ('ler','lower','upper')]
            digits = [5, 6, 7][i]
            return f'{y:.{digits}f} [{lo:.{digits}f},{hi:.{digits}f}]'
        def pct(key):
            return f"{100*rec['relative_'+key]:.1f}"
        size = ['50,000','200,000','10,000,000'][i]
        label = [r'$\code{72}{12}{6}$', 'Gross', 'two-Gross'][i]
        result.append(' & '.join([label,size,estimate('mean'),estimate('oracle'),
            pct('reduction')+' ['+pct('lower')+','+pct('upper')+']',
            f"{rec['mean_only']} / {rec['oracle_only']}"])+r' \\')
    return result

def trajectories():
    from R1.summarize import classify
    r1 = V6/'R1'
    detail = []
    for rate in ['04','06']:
        split = 'test_p'+rate
        trace = np.load(r1/f'{split}_traces.npz')
        eq = np.load(r1/f'{split}_equal_budget.npz')
        flags = np.load(DATA/f'failure_sets/{split}_failures.npz')
        comps = np.load(DATA/f'components/{split}_failures.npz')
        base = flags['bp10']
        labels = classify(trace,base)
        overlap = ((trace['ze']@trace['hz'].T)==3).any(1)
        triples = overlap & (trace['ze'].sum(1)==3)
        assert triples.sum()==(57 if rate=='04' else 24)
        assert (base & flags['bp100'] & ~flags['bposd'])[triples].all()
        assert (comps['bp10_x'] & comps['bp10_z']).sum()==int(rate=='06')
        if rate=='04':
            assert [(base & (labels==k)).sum() for k in
                    ('wrong_logical','transient','slow','oscillating','stuck')] == [415,78,1030,631,1]
            assert (base & flags['bposd']).sum()==1319
        for seed in range(5):
            name=f'gnn_bp10_s{seed}'
            x,z = comps[name+'_x'], comps[name+'_z']
            g = flags[name]
            assert np.array_equal(x|z,g) and np.array_equal(g,trace[name]) and g[triples].all()
            long = (eq[f's{seed}_x']!=0)|(eq[f's{seed}_z']!=0)
            if rate=='04':
                assert np.flatnonzero(triples&~long).tolist()==([18219] if seed==4 else [])
            slow = base & ~g & (labels=='slow')
            eventual = ((trace['bp_x']==0)&(trace['bp_z']==0)).any(1)
            t = (slow.sum(), (slow&eventual).sum())
            cells = []
            for steps,alt in [(10,g),(100,long)]:
                ref = flags['bp'+str(steps)]
                wins,losses=(ref&~alt).sum(),(~ref&alt).sum()
                row = next(r for r in rows(r1/'comparisons.csv') if r['p']=='0.'+rate
                           and int(r['seed'])==seed and r['reference']==f'BP-{steps}'
                           and r['model']==f'GNN-BP-{steps}')
                assert (wins,losses)==(int(row['wins']),int(row['losses']))
                cells.extend([wins,losses,alt.sum()])
            detail.append(' & '.join(map(str,['0.'+rate,seed,*cells[:2],*t,*cells[2:],
                           (x&~z).sum(),(z&~x).sum(),(x&z).sum()]))+r' \\')
    return detail

def circuit_rows(c):
    def fmt(x):
        return f'{x[0]:.3f} [{x[1]:.3f},{x[2]:.3f}]'
    out=[]
    for p in ('0.001','0.003','0.01'):
        tag = 'p010' if p=='0.01' else 'paper_points'
        path = DATA/f'circuit_v2/oracle_v4_{tag}_p{p}_failures.npz'
        with np.load(path) as f:
            a,b = f['mean'], f['oracle']
            assert len(a)==len(b) and len(a)%500==0
            if p=='0.01':
                np.testing.assert_allclose(c[0],[a.mean(),b.mean()])
                rates=[fmt(col) for col in c.T*100]
            else:
                assert not (a|b).any()
                rates=[str(int(a.sum())),str(int(b.sum()))]
            cells=[f'{float(p):.3f}',str(len(a)//500),*rates,str((a&~b).sum()),str((~a&b).sum())]
            out.append(' & '.join(cells)+r' \\')
    return out


def component_rows():
    def span(seq):
        x,y=min(seq),max(seq)
        return str(x) if x==y else f'{x}--{y}'
    result=[]
    for rate in ['04','06']:
        with np.load(DATA/f'components/test_p{rate}_failures.npz') as f:
            for label,keys in [('BP',['bp10']),('GNN-BP',[f'gnn_bp10_s{i}' for i in range(5)])]:
                vals=[]
                for key in keys:
                    x,z=f[key+'_x'],f[key+'_z']
                    vals.append([(x&~z).sum(),(z&~x).sum(),(x&z).sum(),(x|z).sum()])
                cols=['0.'+rate if label=='BP' else '',label]+[span(seq) for seq in zip(*vals)]
                result.append(' & '.join(cols).strip()+r' \\')
    return result


def check_matched_budgets():
    text=(ROOT/'paper/v6/STAR_GNN_BB_v6.tex').read_text(encoding='utf-8')
    rows04=rows(V6/'R1/repair_summary.csv')[:5]
    slow=[100*int(row['slow_repairs'])/int(row['repairs']) for row in rows04]
    assert f'{min(slow):.1f}--{max(slow):.1f}'+r'\%' in text
    for steps in [10,100]:
        for rate in ['0.04','0.06']:
            recs=[r for r in rows(V6/'R1/comparisons.csv') if r['p']==rate
                  and r['model']==f'GNN-BP-{steps}' and r['reference']==f'BP-{steps}']
            assert len(recs)==5
            losses=np.array([int(r['model_failures']) for r in recs])
            red=100*(1-losses/int(recs[0]['reference_failures']))
            ler=losses/int(recs[0]['shots'])
            assert rf'{red.mean():.2f}\%\pm{red.std(ddof=1):.2f}\%' in text
            assert rf'{ler.mean():.4f}\pm{ler.std(ddof=1):.4f}' in text
            for k in ['wins','losses']:
                vals=[int(r[k]) for r in recs]
                assert f'{min(vals)}--{max(vals)}' in text


def generate():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    for line in (V6/'inputs.sha256').read_text().splitlines():
        digest,name = line.split('  ',1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    _,_,c = clustered()
    check_matched_budgets()
    snippets = {'oracle':oracle_rows(), 'trajectory':trajectories(),
                'components':component_rows(), 'circuit':circuit_rows(c)}
    for name, lines in snippets.items():
        path = ROOT/f'paper/v6/{name}_rows.tex'
        source = '\n'.join(lines)+'\n'
        if '--write' in sys.argv:
            path.write_text(source,encoding='utf-8',newline='\n')
        assert path.read_text(encoding='utf-8')==source, path
    print('Verified input hashes, intervals, paired outcomes and v6 rows.')

if __name__=='__main__':
    generate()
