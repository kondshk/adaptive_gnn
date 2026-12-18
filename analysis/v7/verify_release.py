"""Read-only validation of the release, using NumPy and the standard library."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import build_transfer
from replication_paths import ARCHIVE, CODES
from replication_stats import rows, pair

BASE = ARCHIVE.parent
STUDY = BASE/'optuna_v1'


def metadata(folder):
    return json.loads((folder/'result.json').read_text(encoding='utf8'))


def weights():
    """Rebuild model selection from the validation grid, ignoring pruned trials."""
    freeze = json.loads((STUDY/'confirm/frozen.json').read_text())
    candidates = []
    trials = rows(STUDY/'trials.csv')
    for trial in trials:
        d = STUDY/trial['trial']
        result = metadata(d)
        assert sha256((d/'best.pt').read_bytes()).hexdigest() == result['sha256'] == trial['sha256'], d
        if result['pruned']:
            continue
        grid = rows(d/'grid.csv')
        assert len(grid) == 108
        for r in grid:
            k,g = int(r['steps']),float(r['scale'])
            candidates.append((int(r['failures']), k, abs(1-g), g, d.name, int(trial['depth'])))
    assert len(trials) == 47 and len(candidates) == 37*108
    for label,selected in [('winner',min(candidates)),
                           ('fast',min(c for c in candidates if c[1]==6 and c[-1]==3))]:
        cfg = freeze[label]
        expected = tuple(cfg[key] for key in ('failures','steps','scale','trial','depth'))
        assert selected[:2]+selected[3:] == expected
        for j in range(1,5):
            d = (STUDY/'confirm' if j<3 else ARCHIVE)/(cfg['trial']+f'_s{j}')
            assert metadata(d)['seed']==j
            assert sha256((d/'best.pt').read_bytes()).hexdigest()==metadata(d)['sha256'], d
            assert json.loads((d/'params.json').read_text())==json.loads((STUDY/cfg['trial']/'params.json').read_text())
    print('Verified validation selection, 47 trial weights and eight additional training runs.')


def timings(folder):
    for stem in ('runtime','direct','control_time'):
        groups=defaultdict(list)
        with (folder/(stem+'_raw.csv')).open(newline='') as f:
            for r in csv.DictReader(f):
                for seed in [r['seed'],'all']:
                    groups[seed,r['batch'],r['model']].append(int(r['ns']))
        for row in rows(folder/(stem+'.csv')):
            times=np.asarray(groups.pop((row['seed'],row['batch'],row['model'])))*1e-9
            assert len(times)==int(row['n'])
            measured=[times.mean(),*np.quantile(times,[.5,.95,.99])]
            archived=[float(row[k]) for k in ['mean_s','median_s','p95_s','p99_s']]
            np.testing.assert_allclose(measured,archived,rtol=1e-10,atol=1e-14)
        assert not groups


def outcomes(n,folder,replay):
    with np.load(folder/'masks.npz') as d, np.load(folder/'iterations.npz') as it:
        for row in rows(folder/'counts.csv'):
            key=row['model']
            failure,mismatch=d[key],d[key+'_mismatch']
            assert len(failure)==int(row['shots'])==20000
            assert failure.sum()==int(row['failures'])
            assert mismatch.sum()==int(row['mismatch'])
            assert (~mismatch&failure).sum()==int(row['logical_only'])
            assert not (mismatch&~failure).any()
            if key.startswith('early_'):
                assert it[key].shape==(2,20000)
                assert it[key].max()<=int(key.split('_')[-1])
                np.testing.assert_allclose(it[key].mean(1),[float(row['mean_z']),float(row['mean_x'])])
        rng=np.random.default_rng(106000+n)
        for row in rows(folder/'paired.csv'):
            def group(key):
                return np.stack([d[k] for k in [key] if k in d] or
                    [d[key.replace('fast_',f'fast{j}_').replace('deep_',f'deep{j}_')] for j in range(5)])
            computed=pair(group(row['model']),group(row['ref']),rng)
            for k,x in computed.items():
                assert np.isclose(x,float(row[k]),rtol=1e-9,atol=1e-10),(folder,row['model'],row['ref'],k)
    if replay:
        for filename in ['masks.npz','iterations.npz']:
            with np.load(folder/filename) as a,np.load(replay/folder.name/filename) as b:
                assert set(a.files)==set(b.files)
                for key in a.files:
                    np.testing.assert_array_equal(a[key],b[key],err_msg=f'{folder.name} {key}')
                print(folder.name,filename,len(a.files),'replay arrays matched')
    print(folder.name,'paired outcomes verified')


def main():
    if not __debug__:
        raise RuntimeError('Run without -O so checks are active.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,help='Also compare masks and iterations in an independent BB_REPLAY_DIR')
    args=parser.parse_args()
    if args.replay and args.replay.resolve()==ARCHIVE.resolve():
        raise ValueError('Specify a new replay directory')
    weights()
    for n,code in CODES.items():
        outcomes(n,ARCHIVE/code,args.replay)
        timings(ARCHIVE/code)
    build_transfer.verify()
    print('Release checks passed.')


if __name__=='__main__':
    main()
