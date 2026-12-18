"""Render the two manuscript figures from archived failure flags and timing logs."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'paper/v7/transfer/figures'
BASE=ROOT/'results/v7'
FOLDERS=[BASE/'replication'/f for f in ['72_12_6','144_12_12','288_12_18']]
COL=['#304660','#008272','#7260a6','#b44e17']
MARK=['o','D','s','^']
NAMES=['BP-10','GNN-BP-10','BP-100','Serial BP-OSD']
plt.rcParams.update({'font.size':8,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.linewidth':.6,'pdf.fonttype':42,'xtick.major.size':3,'ytick.major.size':3})

def estimate(d,k,seeds,rng):
    if '{}' in k:
        total=np.stack([d[k.format(i)] for i in range(seeds)]).sum(0)
        n=len(total)
        counts=np.bincount(total.astype(int),minlength=seeds+1)
        draws=rng.multinomial(n,counts/n,20000)
        lo,hi=np.quantile(draws@np.arange(seeds+1)/n/seeds,[.025,.975])
        p=total.mean()/seeds
    else:
        n=len(d[k])
        p=d[k].mean()
        z=1.95996398454
        mean=(p+z*z/(2*n))/(1+z*z/n)
        delta=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        lo,hi=mean-delta,mean+delta
    assert n==20000
    return 100*np.array([p,p-lo,hi-p])

def accuracy():
    rng=np.random.default_rng(120001)
    fig,aa=plt.subplots(1,2,figsize=(7.04,2.88))
    for panel,ax in enumerate(aa):
        if panel==0:
            d=[dict(np.load(BASE/'optuna_v1/confirm'/f'outcomes_{p:02d}.npz')) for p in (2,4,6)]
            keys=['BP10','winner10_s{}','BP100','OSD']
            names=['0.02','0.04','0.06']
            ax.set_yscale('log')
            ax.set_ylim(.49,42)
            ax.set_yticks([.5,1,2,5,10,20,40])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
            ax.set_ylabel('Block logical error rate (%)')
            ax.set_xlabel('Nominal physical error rate')
            ax.set_title('(a)  Rate sweep on [[72,12,6]]',loc='left',fontsize=9)
        else:
            d=[dict(np.load(f/'masks.npz')) for f in FOLDERS]
            keys=['fixed_BP_10','fixed_deep{}_10','fixed_BP_100','OSD']
            names=['[[72,12,6]]','Gross','two-Gross']
            ax.set_ylim(-.3,12)
            ax.set_yticks(range(0,13,2))
            ax.set_ylabel('Block logical error rate (%)')
            ax.set_title('(b)  Transfer at $p=0.04$',loc='left',fontsize=9)
            ax.set_xlabel('BB code')
            ax.text(2.28,.32,'*',color=COL[3],ha='center',fontsize=10)
        ax.set_xticks(range(3),names)
        ax.grid(axis='y',color='#dce1e6',lw=.6)
        for j,key in enumerate(keys):
            points=np.stack([estimate(v,key,5 if panel else 3,rng) for v in d]).T
            x=np.arange(3)+(j-1.5)*(.145 if panel else 0)
            ax.errorbar(x,points[0],yerr=points[1:],color=COL[j],label=NAMES[j],
                        marker=MARK[j],ms=6 if j==2 else 4,lw=1.05,elinewidth=.95,capsize=2,
                        markerfacecolor='none' if j==2 else COL[j],
                        linestyle=['--','-',':','-.'][j] if not panel else 'none')
        ax.set_xlim(-.37,2.37)
    fig.legend(*aa[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,
               columnspacing=2.2,bbox_to_anchor=(.51,1.005))
    fig.subplots_adjust(top=.795,bottom=.175,left=.083,right=.985,wspace=.29)
    fig.savefig(OUT/'fig_transfer.pdf')
    plt.close(fig)

def timing():
    fig,axes=plt.subplots(1,3,figsize=(7.04,2.58))
    for i,(ax,f,title) in enumerate(zip(axes,FOLDERS,['[[72,12,6]]','Gross','two-Gross'])):
        with (f/'runtime.csv').open() as stream:
            times={r['model']:float(r['median_s']) for r in csv.DictReader(stream)
                   if r['seed']=='all' and r['batch']=='64'}
        with (f/'summary.csv').open() as stream:
            rates={r['model']:100*float(r['ler']) for r in csv.DictReader(stream)}
        keys=['early_BP_'+str(k) for k in (6,10,15,100)]
        xs=np.array([times[k]*1000 for k in keys])
        ys=np.array([rates[k] for k in keys])
        ax.plot(xs,ys,'o--',ms=3.5,color=COL[0],lw=.9)
        for j,(x,y,cap) in enumerate(zip(xs,ys,[6,10,15,100])):
            ax.annotate(str(cap),(x,y),xytext=(2 if j==3 else 4,8 if j==3 else 2),
                        ha='center' if j==3 else 'left',textcoords='offset points',fontsize=7,color=COL[0])
        key='early_fast_6'
        ax.scatter(times[key]*1000,rates[key],marker='D',s=23,c=COL[1],edgecolors='white',lw=.5,zorder=4)
        ax.annotate('GNN-BP-6',(times[key]*1000,rates[key]),xytext=(-18,-19),textcoords='offset points',
                    fontsize=7.5,color=COL[1],weight='bold',arrowprops={'arrowstyle':'-','lw':.65,'color':COL[1]})
        ax.set_title(title,fontsize=9)
        ax.set_ylim(0,19)
        ax.set_yticks([0,4,8,12,16])
        ax.grid(axis='y',color='#dce1e6',lw=.6)
        ax.set_xlim(0,xs[-1]*1.1)
        ax.set_xlabel('Time per batch (ms)')
    axes[0].set_ylabel('Block LER (%)')
    fig.subplots_adjust(left=.075,right=.99,bottom=.21,top=.89,wspace=.24)
    fig.savefig(OUT/'fig_deployment.pdf')
    plt.close(fig)

def pipeline():
    from matplotlib.patches import FancyBboxPatch
    fig=plt.figure(figsize=(7.04,2.02))
    a=fig.add_axes([0,0,1,1])
    a.set_xlim(0,700)
    a.set_ylim(0,200)
    a.set_axis_off()
    def box(x,y,w,h,t,b,c=COL[0],fill='#f3f6f9'):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=5',
                                  facecolor=fill,edgecolor=c,linewidth=.85))
        a.text(x+w/2,y+h/2+8,t,weight='bold',fontsize=8.2,ha='center',va='center',color=c)
        a.text(x+w/2,y+h/2-8,b,fontsize=8,ha='center',va='center',color=COL[0])
    def arrow(x,y,z,w,c=COL[0]):
        a.annotate('',xy=(z,w),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=.9,
                   shrinkA=0,shrinkB=0,color=c,mutation_scale=8))
    a.text(4,182,'A   |   Learned prior for Z errors',fontsize=9,weight='bold',color=COL[1])
    box(4,101,108,50,'Input',r'$s_x$ and prior $\ell$')
    box(145,130,172,42,'Seven-layer GNN',r'Direct inference, $g=1.125$',COL[1],'#eaf7f4')
    box(145,80,172,42,'Three-layer GNN',r'Precomputed table, $g=1$',COL[1],'#eaf7f4')
    arrow(112,126,145,151)
    arrow(112,126,145,101)
    arrow(317,151,355,126,COL[1])
    arrow(317,101,355,126,COL[1])
    box(355,101,119,50,'Adjusted prior',r'$\Lambda_{z,i}=\ell+g\Delta_i$')
    arrow(474,126,502,126)
    box(502,101,116,50,'Flooding BP',r'Use $H_x$ and $s_x$')
    arrow(618,126,656,126)
    a.text(674,126,r'$\hat{e}_z$',ha='center',va='center',fontsize=12,color=COL[0])
    a.text(4,63,'B   |   Unchanged prior for X errors',fontsize=9,weight='bold',color=COL[0])
    box(4,4,108,46,'Input',r'$s_z$ and prior $\ell$')
    arrow(112,27,355,27)
    box(355,4,119,46,'Channel prior',r'$\Lambda_{x,i}=\ell$')
    arrow(474,27,502,27)
    box(502,4,116,46,'Flooding BP',r'Use $H_z$ and $s_z$')
    arrow(618,27,656,27)
    a.text(674,27,r'$\hat{e}_x$',ha='center',va='center',fontsize=12,color=COL[0])
    fig.savefig(OUT/'fig_reduced.pdf')
    plt.close(fig)

def paired_rows():
    dest=OUT.parent/'paired_rows.tex'
    body=[]
    for idx,(name,f) in enumerate(zip([r'$\code{72}{12}{6}$','Gross','two-Gross'],FOLDERS)):
        d=dict(np.load(f/'masks.npz'))
        with (f/'mechanism.csv').open() as stream:
            diag={r['model']:r for r in csv.DictReader(stream)}
        if idx:body.append(r'\midrule')
        for i in range(5):
            fixed=f'fixed_deep{i}_10'
            early=f'early_fast{i}_6'
            fields=[name if not i else '',str(i)]
            for model,ref in [(fixed,'fixed_BP_10'),(early,'early_BP_10')]:
                repair=int((d[ref]&~d[model]).sum())
                new=int((~d[ref]&d[model]).sum())
                assert d[ref].sum()-repair+new==d[model].sum()
                fields.extend(map(str,[int(d[model].sum()),repair,new]))
                if model==fixed:
                    assert repair==int(diag[model]['repairs'])
                    fields.append(diag[model]['late_repairs'])
            body.append(' & '.join(fields)+r' \\')
    dest.write_text('\n'.join(body)+'\n',encoding='utf8')

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    accuracy()
    timing()
    pipeline()
    paired_rows()
