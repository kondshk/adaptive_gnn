"""Check frozen study outputs and render a compact comparison with Matplotlib."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

D=Path(__file__).resolve().parents[2]/'results/v7/optuna_v1'
E=D/'confirm'
def get(name):
    with (E/name).open() as f:
        return list(csv.DictReader(f))
def config(name):
    return json.loads((E/name).read_text())

def check():
    trials=get('../trials.csv')
    frozen=config('frozen.json')
    n=0
    for item in trials:
        folder=D/item['trial']
        assert hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()==item['sha256']
        if item['pruned']=='False':
            rows=get('../'+item['trial']+'/grid.csv')
            assert len(rows)==108 and int(item['failures'])==min(int(q['failures']) for q in rows)
            n+=1
    assert frozen['winner']['failures']==min(int(t['failures']) for t in trials if t['pruned']=='False')
    print(len(trials),'attempts',n,'completed')
    for rate in [2,4,6]:
        paths=np.load(E/f'outcomes_{rate:02d}.npz')
        for key in paths.files:
            assert paths[key].dtype==bool and paths[key].shape==(20000,)
        for rec in get('summary.csv'):
            if float(rec['rate'])!=rate/100: continue
            members=[f for f in paths.files if f.rsplit('_s',1)[0]==rec['model']]
            assert len(members)==int(rec['seeds'])
            assert np.isclose(float(rec['ler']),np.mean([paths[k] for k in members]))
    for r in get('pairs.csv')+get('cached_summary.csv'):
        assert np.isclose(float(r['gain_pp']),100*(float(r['ref_ler'])-float(r['ler'])))
        assert float(r['lo_pp'])<=float(r['gain_pp'])<=float(r['hi_pp'])
    for rate in (2,4,6):
        cached=np.load(E/f'cached_{rate:02d}.npz')
        study=np.load(E/f'outcomes_{rate:02d}.npz')
        for item in get('precision.csv'):
            if round(100*float(item['rate']))!=rate: continue
            key=item['model']+'_s'+item['seed']
            assert int(item['mismatches'])==np.count_nonzero(cached[key]!=study[key])
            assert int(item['cached_failures'])==int(cached[key].sum())
        for item in get('cached_summary.csv'):
            if round(100*float(item['rate']))!=rate: continue
            assert np.isclose(float(item['ler']),np.mean([cached[item['model']+'_s'+str(j)] for j in range(3)]))
    for prefix in ['', 'cache_', 'replay_', 'extra_']:
        if not (E/(prefix+'timing.csv')).exists(): continue
        raw=get(prefix+'raw.csv')
        for r in get(prefix+'timing.csv'):
            a=[float(t['seconds']) for t in raw if r['model']==t['model'] and t['batch']==r['batch']]
            assert len(a)==int(r['n']) and np.isclose(np.median(a),float(r['median_s']))
    print('Trial and paired-outcome checks passed')

def plot():
    ink='#132e44'; blue='#325e98'; teal='#027461'; brown='#93490b'; grey='#586b7b'
    frozen=config('frozen.json')
    q=frozen['winner']
    k=q['steps']
    core=f"{q['depth']} layers, width {q['width']}"
    full=f'BP{k}'
    fast=frozen['fast']
    times={(r['model'],int(r['batch'])):float(r['median_s']) for r in get('replay_timing.csv')}
    times.update({(r['model'],int(r['batch'])):float(r['median_s']) for r in get('extra_timing.csv') if r['model']!='BP10'})
    summary={(r['model'],round(float(r['rate'])*100)):float(r['ler'])*100 for r in get('summary.csv')}
    summary.update({(r['model'],round(float(r['rate'])*100)):float(r['ler'])*100 for r in get('cached_summary.csv')})
    labels=[('BP6','BP-6',blue),('BP10','BP-10',blue),(full,f'BP-{k}',blue),('BP24','BP-24',blue),('BP100','BP-100',blue),
            ('fast','Fast GNN + BP-6',teal),('original','Original GNN + BP-10 *',grey),
            ('winner10','Tuned GNN + BP-10',teal),('winner',f'Tuned GNN + BP-{k}',teal),
            ('winner100','Tuned GNN + BP-100',teal),
            ('frequency10','Frequency rule + BP-10 *',grey),('OSD','Serial BP-OSD',brown)]
    fig=plt.figure(figsize=(12,8.35))
    def text(x,y,s,sz=10,c=ink,bold=False,ha='left',font='DejaVu Sans'):
        fig.text(x,y,s,va='center',ha=ha,fontsize=sz,color=c,fontweight='bold' if bold else 'normal',family=font)
    def rule(y):
        fig.add_artist(plt.Line2D([.037,.966],[y,y],linewidth=.8,color='#dae5ec'))
    text(.037,.942,'Learned priors and flooding BP on the [[72,12,6]] code',18,bold=True)
    text(.037,.891,'Block logical error rate at three nominal noise levels and CPU decoding time at p = 4%',12,grey)
    text(.037,.810,'Decoder',11,bold=True)
    text(.459,.841,'Block LER',11,bold=True,ha='center')
    text(.836,.841,'Median time per call',11,bold=True,ha='center')
    for x,s in [(.35,'p = 2%'),(.47,'p = 4%'),(.59,'p = 6%'),(.764,'1 shot (s)'),(.917,'64 shots (s)')]:
        text(x,.791,s,10,grey,True,'center')
    for j,(key,name,color) in enumerate(labels):
        y=.743-j*.043
        if j in (0,5,10):rule(y+.022)
        text(.037,y,name,11,color,key in ['winner','fast'])
        for x,r in zip([.35,.47,.59],[2,4,6]):
            text(x+.04,y,f'{summary[key,r]:.3f}%',11,color,key in ('winner','fast'),'right','DejaVu Sans Mono')
        for x,b in zip([.764,.917],[1,64]):
            val=times.get((key,b))
            text(x+.046,y,'—' if val is None else f'{val:.7f}',10.5,color,key in ('winner','fast'),'right','DejaVu Sans Mono')
    rule(.246)
    text(.037,.206,f"Tuned GNN uses {core}, with cached priors and neural fallback. Fast GNN uses 3 layers, width {fast['width']}.",10,ink)
    text(.037,.165,'Each rate uses 20,000 paired shots at bias 20. Means use three training seeds for both tuned variants and five for the original.',10,grey)
    text(.037,.124,'Median CPU times on an Intel Core Ultra 9 185H include inference and BP after setup. * Separate timing run with the same protocol.',9.9,grey)
    text(.037,.083,'Serial BP-OSD can stop early. The 100-step GNN evaluation is exploratory. Cache misses can increase latency substantially.',10,grey)
    fig.savefig(E/'comparison.png',dpi=150,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    check()
    plot()
