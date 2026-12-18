"""Local Matplotlib summary of the two distinct deployment choices."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from replication_stats import R,CODES,rows

def main():
    rates=[{r['model']:100*float(r['ler']) for r in rows(R/f/'summary.csv')} for f in CODES]
    t=[{r['model']:float(r['median_s']) for r in rows(R/f/'runtime.csv')
         if r['seed']=='all' and r['batch']=='64'} for f in CODES]
    names=['[[72,12,6]]','[[144,12,12]]','[[288,12,18]]']
    ink='#172b45'
    gray='#465e73'
    teal='#00746b'
    plum='#98481b'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
                         'xtick.color':gray,'ytick.color':ink})
    fig=plt.figure(figsize=(12.2,8.0),facecolor='white')
    def label(x,y,msg,size=11,c=ink,bold=False,ha='left'):
        fig.text(x,y,msg,fontsize=size,color=c,fontweight='bold' if bold else 'normal',ha=ha,va='center')
    label(.044,.95,'Learned priors for flooding BP across three BB codes',20,bold=True)
    label(.045,.904,'Independent X and Z errors   /   p = 0.04, bias 20   /   20,000 paired shots per code   /   Five training seeds on [[72,12,6]]',10.5,gray)
    label(.045,.839,'Seven-layer GNN    |    Block error at a fixed BP budget',14,bold=True)
    ax=fig.add_axes([.17,.558,.77,.204])
    ax.set_xlim(-.15,11);ax.set_ylim(-.46,2.46)
    ax.set_xticks(range(12),[f'{i}%' for i in range(12)])
    ax.set_yticks([2,1,0],names)
    ax.tick_params(length=0,pad=8)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#dce5eb',lw=.8)
    series=[('fixed_BP_10','BP-10',ink,'o'),('fixed_deep_10','GNN-BP-10',teal,'D'),
            ('fixed_BP_100','BP-100','#6a73a0','s'),('OSD','Serial BP-OSD, cap 100',plum,'^')]
    for i,r in enumerate(rates):
        ax.plot([r['fixed_BP_10'],r['fixed_deep_10']],[2-i+.125]*2,c='#a1cbcb',lw=3,zorder=1)
    for j,(model,title,color,m) in enumerate(series):
        y=np.array([2,1,0])+(.125 if j<2 else -.16)
        ax.plot([r[model] for r in rates],y,linestyle='none',ms=9,marker=m,mfc=color,mec='white',
                label=title,zorder=3)
    ax.legend(ncol=4,frameon=False,bbox_to_anchor=(.45,1.25),loc='upper center',fontsize=10.5,
              handletextpad=.25,columnspacing=1.7)
    label(.045,.48,'Serial BP-OSD uses its own stopping rule. Its two-Gross estimate is preliminary (5 failures). Lower is better.',10,gray)
    label(.045,.411,'Three-layer GNN with table lookup    |    Stop on the first syndrome match',14,bold=True)
    cols=[.046,.31,.477,.636,.795,.946]
    for x,h in zip(cols,['Code','BP-10 LER','GNN-BP-6 LER','BP-10 (s)','GNN-BP-6 (s)','Time saved']):
        label(x,.35,h,10,gray,True,ha='left' if x==cols[0] else 'right')
    for i,(name,r,tt) in enumerate(zip(names,rates,t)):
        y=.301-.058*i
        if i%2==0:
            fig.add_artist(Rectangle((.037,y-.027),.925,.054,transform=fig.transFigure,
                                     facecolor='#eff5f7',zorder=-1))
        a,b=tt['early_BP_10'],tt['early_fast_6']
        for j,value in enumerate([name,f"{r['early_BP_10']:.3f}%",f"{r['early_fast_6']:.3f}%",
                                  f'{a:.7f}',f'{b:.7f}',f'{100*(1-b/a):.1f}%']):
            label(cols[j],y,value,11.5,teal if j in (2,4,5) else ink,j in (2,4,5),
                  ha='left' if j==0 else 'right')
    label(.045,.112,'Times are median seconds per 64-shot batch on an Intel Core Ultra 9 185H, excluding setup. Single-shot gains were inconsistent.',10,gray)
    label(.045,.072,'Both components are decoded. The GNN adjusts only the Z prior. Each model uses the same trained weights across all three codes.',10,gray)
    fig.savefig(R/'comparison.png',dpi=148)
    plt.close(fig)

if __name__=='__main__':main()
