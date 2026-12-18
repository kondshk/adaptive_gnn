"""Build only the eight v6 vector figures. Run in a checkout with pdfLaTeX."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tables import ROOT, HERE, DATA, clustered

OUT = ROOT/'paper/v6/figures'

def plots():
    plt.rcParams.update({'font.size':8, 'legend.fontsize':7.5, 'pdf.fonttype':42,
                         'axes.spines.top':False, 'axes.spines.right':False})
    v, drift, circ = clustered()
    fig, ax = plt.subplots(figsize=(3.55,3.25))
    pos = np.arange(len(v))
    for j,(label,marker,color) in enumerate(zip(
        ['Oracle','Frozen initial rates','Uniform','Decoded frequency','GNN history'],
        '^sDvo',['#008665','#c64d12','#a54587','#be8200','#0056a6'])):
        y,lo,hi = drift[:,:,j].T*100
        ax.errorbar(pos+(j-2)*.145,y,yerr=[y-lo,hi-y],fmt=marker,ms=4.2,
                    capsize=1.8,color=color,label=label,lw=1.)
    ax.set_xticks(pos, [f'{x:g}' for x in v])
    ax.set(xlabel='Volatility per shot, $v$',ylabel='Block failure rate (%)',ylim=(0,10))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dddddd',lw=.5)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,
              columnspacing=.5,handletextpad=.25)
    fig.savefig(OUT/'fig_F3_drift_adaptation.pdf',bbox_inches='tight',pad_inches=.05)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.45,2.75))
    for j,(label,marker,color) in enumerate([('Mean prior','o','#0056a6'),('Oracle','s','#c64d12')]):
        y,lo,hi = circ[:,j]*100
        x = 2+(j-.5)*.36
        ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt=marker,ms=5,color=color,
                    capsize=3,label=label,lw=1.2)
        ax.text(x,hi+.06,['269','120'][j],ha='center',color=color)
        for i,p in enumerate(('0.001','0.003')):
            rec=json.loads((DATA/'circuit_v2/oracle_v4_paper_points.json').read_text())['p'+p]
            assert rec[['mean','oracle'][j]+'_failures']==0
            ax.plot(i+(j-.5)*.36,0,marker,mfc='white',mec=color,ms=5)
    for i in (0,1):
        ax.text(i,.1,'0 failures',ha='center',color='#4b5056',fontsize=7)
    ax.set_xticks(range(3),['0.001','0.003','0.010'])
    ax.set(xlabel='Nominal circuit rate, $p$',ylabel='Block failure rate (%)',
           xlim=(-.45,2.55),ylim=(-.06,1.8))
    ax.set_yticks([0,.5,1,1.5])
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#ddd',lw=.5)
    ax.legend(loc='upper left',frameon=False)
    fig.savefig(OUT/'fig_F6_circuit_oracle.pdf',bbox_inches='tight',pad_inches=.05)
    plt.close(fig)

def build():
    OUT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        for stem in ('fig_tannergnn_arch','fig_experimental_pipeline','fig_interleaved_pipeline'):
            folder = HERE/'diagrams'
            subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error',str(folder/(stem+'.tex'))],
                           cwd=tmp,check=True)
            shutil.copyfile(tmp/(stem+'.pdf'), OUT/(stem+'.pdf'))
    for name in ['F1_baseline_decomp','F4_phase4_ler','F2_oracle_gap']:
        subprocess.run([sys.executable,'-B',str(ROOT/'figures'/('gen_'+name+'.py'))],
                       cwd=ROOT,check=True,env=dict(os.environ,PAPER_V6='1'))
        src=ROOT/'figures'/('fig_'+name+'.pdf')
        shutil.copyfile(src,OUT/src.name)
    plots()
    # PNGs are review previews of the vector originals.
    if shutil.which('pdftoppm'):
        (OUT/'png').mkdir(exist_ok=True)
        for pdf in OUT.glob('fig_*.pdf'):
            subprocess.run(['pdftoppm','-r','200','-singlefile','-png',str(pdf),
                            str(OUT/'png'/pdf.stem)],check=True)

if __name__=='__main__':
    build()
