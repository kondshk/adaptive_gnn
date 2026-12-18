"""Figures computed only from the paired sweep and same-machine CPU replay."""
from paired_bc import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from matplotlib.lines import Line2D
import json

ink,muted,grid='#172f44','#496071','#dce4ea'
base,gnn,osd='#355eaa','#00836e','#b05118'
plt.rcParams.update({'font.size':10.5,'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,
                     'ytick.color':muted,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})


def csvrows(name):
    with (DEST/name).open() as f:
        return list(csv.DictReader(f))


def row(name,rate=.04):
    return next(r for r in absolute if r['model']==name and float(r['p'])==rate)


def output(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(DEST/(name+'.'+ext),dpi=155,bbox_inches='tight',pad_inches=.19)
    plt.close(fig)


def plot_main():
    fig=plt.figure(figsize=(12,6.05))
    ax=fig.add_axes([.085,.253,.50,.525])
    spec=[('BP10','BP-10',base,'o','-'),('V6_10','GNN-BP-10',gnn,'D','-'),
          ('BP100','BP-100',base,'^','--'),('V6_100','GNN-BP-100',gnn,'v','--'),
          ('OSD','Serial BP-OSD',osd,'s',':')]
    fig.text(.018,.955,'Decoder performance across physical error rates',fontsize=18,weight='bold')
    fig.text(.018,.899,'[[72,12,6]] BB code    /    Z bias 20    /    20,000 fresh paired shots per rate    /    One GNN pass before BP',color=muted,fontsize=11.3)
    ax.set_yscale('log')
    for key,label,c,mark,style in spec:
        data=[r for r in absolute if r['model']==key]
        x=np.asarray([float(r['p'])*100 for r in data])
        y,lo,hi=[np.array([float(r[k])*100 for r in data]) for k in ('ler','lower','upper')]
        ax.plot(x,y,color=c,label=label,ls=style,lw=1.7,marker=mark,ms=5.7,
                mfc='white' if key.startswith('BP') else c,mec=c,mew=1)
        ax.vlines(x,lo,hi,lw=.92,color=c,alpha=.7)
    ax.set_xticks(np.arange(1,9),['1*','2','3','4','5','6','7','8'])
    ticks=[.05,.1,.2,.5,1,2,5,10,20,50]
    ax.set_yticks(ticks,[str(v) for v in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set(xlim=(.78,8.18),ylim=(.03,68),xlabel='Nominal physical error rate (%)',ylabel='Block logical error rate (%)  ·  log scale')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=grid,lw=.8)
    ax.tick_params(length=0,pad=6)
    ax.axvline(4,color=muted,lw=.9,ls=':',zorder=0)
    fig.legend(*ax.get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.011,.873),
               frameon=False,ncol=5,fontsize=10.8,handlelength=3.1,columnspacing=2.0)
    a=fig.add_axes([.63,.215,.356,.565])
    a.axis('off')
    a.set(xlim=(0,1),ylim=(0,1))
    a.text(.01,.94,'At 4% physical noise',fontsize=13,weight='bold')
    for x,s,align in [(.01,'Decoder','left'),(.60,'Block LER','right'),(.984,'Seconds / shot','right')]:
        a.text(x,.825,s,fontsize=10,color=muted,ha=align,weight='bold')
    a.axhline(.793,color=grid)
    for j,(key,label,c,mark,style) in enumerate(spec):
        y=.706-.129*j
        a.plot(.028,y,marker=mark,ms=6,mec=c,mfc='white' if key.startswith('BP') else c)
        a.text(.076,y,label,fontsize=10.5,va='center')
        a.text(.60,y,f"{100*float(row(key)['ler'])+1e-10:.2f}%",ha='right',va='center',weight='bold',color=c)
        a.text(.984,y,f"{timings[(key if key!='V6_10' else 'V6',1)]:.6f}",ha='right',va='center',family='DejaVu Sans Mono')
        a.axhline(y-.067,color=grid,lw=.8)
    a.text(.01,.036,'Lower is better in both columns.',color=muted,fontsize=10)
    fig.text(.018,.108,'GNN curves average five frozen models. Bars give 95% pointwise intervals from shot resampling for GNNs and Wilson intervals for baselines.',color=muted,fontsize=9.7)
    fig.text(.018,.070,'* Fewer than 100 failures per decoder at 1%. CPU times are medians over 501 individual shots on an Intel Core Ultra 9 185H, with seed 0 for GNNs.',color=muted,fontsize=9.7)
    fig.text(.018,.032,'Fixed-step C++ flooding BP, PyTorch GNN with two CPU threads, and serial ldpc BP-OSD-CS order 10 with early stopping and a 100-step cap.',color=muted,fontsize=9.7)
    # Let LaTeX typeset the full caption in the paper.
    for item in fig.texts:
        item.set_visible(False)
    fig.savefig(DEST/'main_ler_body.pdf',bbox_inches='tight',pad_inches=.04)
    for item in fig.texts:
        item.set_visible(True)
    output(fig,'main_ler')


def plot_speed():
    fig=plt.figure(figsize=(11,5.8))
    fig.text(.02,.95,'Reduced GNN inference at a fixed noise rate',fontsize=17,weight='bold')
    fig.text(.02,.889,'[[72,12,6]] BB code    /    p = 0.04    /    Z bias 20    /    Intel Core Ultra 9 185H',color=muted,fontsize=11.3)
    keys=['A1','A4','LUT','BP10','BP24','BP100','OSD']
    labels=['Full graph, Z only','Reduced graph','Reduced lookup','BP-10','BP-24','BP-100','Serial BP-OSD']
    colors=[gnn,gnn,gnn,base,base,base,osd]
    ax=fig.add_axes([.215,.265,.49,.501])
    ax.set_xscale('log')
    x=[timings[k,1] for k in keys]
    for i,k in enumerate(keys):
        rows=next(r for r in latency if r['decoder']==k and int(r['batch'])==1)
        ax.plot([float(rows['q25_s']),float(rows['q75_s'])],[i,i],lw=4,color=colors[i],alpha=.55)
        ax.plot(x[i],i,'o',ms=8,color=colors[i],mec='white')
    ax.set_yticks(range(len(keys)),labels)
    ax.set_ylim(6.6,-.6)
    ax.grid(axis='x',color=grid)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    ax.set_xlim(min(x)/1.55,max(x)*1.6)
    ticks=[v for v in [.00001,.00003,.0001,.0003,.001,.003,.01,.03,.1] if ax.get_xlim()[0]<v<ax.get_xlim()[1]]
    ax.set_xticks(ticks,[str(v) if v>=.0001 else f'{v:.5f}' for v in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel('Median single-shot decoding time in seconds (log scale)',labelpad=9)
    for u,s in [(.851,'Seconds'),(.976,'Block LER')]:
        fig.text(u,.796,s,ha='right',weight='bold',fontsize=10.5)
    for i,k in enumerate(keys):
        y=.265+.501*(6.6-i)/7.2
        fig.text(.851,y,f'{x[i]:.6f}',ha='right',va='center',family='DejaVu Sans Mono')
        fig.text(.976,y,f"{100*float(row(k)['ler'])+1e-10:.2f}%",ha='right',va='center',weight='bold',color=colors[i])
    fig.text(.02,.110,'Intervals show the middle 50% of 501 CPU timings. LER uses 20,000 paired shots. The learned rows use one training seed and 10 BP steps.',fontsize=9.6,color=muted)
    fig.text(.02,.069,f"Each table holds 30,856 values at one nominal rate. Median setup took {meta['median_table_build_s']:.4f} seconds outside the timed calls.",fontsize=9.6,color=muted)
    fig.text(.02,.029,'Flooding uses the same compiled kernel throughout. Serial BP-OSD can terminate early and uses a separate native library.',fontsize=9.6,color=muted)
    output(fig,'cpu_service')


if __name__=='__main__':
    absolute=csvrows('absolute.csv')
    latency=csvrows('latency.csv')
    timings={(r['decoder'],int(r['batch'])):float(r['median_s']) for r in latency}
    meta=json.loads((DEST/'hardware.json').read_text())
    plot_main()
    plot_speed()
