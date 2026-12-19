import pandas as pd,matplotlib as mpl,sys; mpl.use('Agg'); import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':11,'axes.linewidth':1.2,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
r=pd.concat([pd.read_csv(f'results/integrated_results_{d}.csv') for d in('KYRBS','YRBSS')]).set_index(['data','model','endpoint','metric'])
rows=[('staged','Integrated staged'),('pooled','Single label'),('binary','Direct binary'),('flat','Four category'),('flat_lr','Four category\nlogistic')]
cols=[('auroc','AUROC'),('auprc','AUPRC'),('sens','Sensitivity at equal\nflagged proportion')]
fig,ax=plt.subplots(2,3,figsize=(10.4,6.6),sharey=True)
for i,(e,en) in enumerate((('plan','Plan or attempt'),('attempt','Attempt'))):
    for j,(m,mn) in enumerate(cols):
        a=ax[i,j]
        for k,(key,_) in enumerate(rows):
            for d,c,mk,o in(('KYRBS','#1f5aa6','o',-.16),('YRBSS','#c94f24','s',.16)):
                q=key if m!='sens' else ('cascade' if key=='staged' else key+'_matched'); v=r.loc[(d,q,e,m)]
                a.plot([v.lo,v.hi],[k+o]*2,color=c,lw=2,solid_capstyle='round'); a.plot(v.est,k+o,mk,color=c,ms=7.5,mec='white',mew=1)
        a.set_ylim(len(rows)-.45,-.55); a.set_yticks(range(len(rows)),[x for _,x in rows]); a.tick_params(axis='y',length=0); a.grid(axis='x',color='#e6e8ec',lw=.8); a.set_axisbelow(True); a.axhspan(-.5,.5,color='#f1f4f9',zorder=0); a.margins(x=.08)
        a.set_xlabel(mn); a.set_title('ABCDEF'[3*i+j],loc='left',fontweight='bold',fontsize=14)
        if j==1: a.set_title(en,fontsize=12)
h=[plt.Line2D([],[],color=c,marker=mk,ms=7.5,lw=2,mec='white') for c,mk in(('#1f5aa6','o'),('#c94f24','s'))]
fig.legend(h,['KYRBS test','YRBSS external'],loc='lower center',ncol=2,frameon=False); fig.tight_layout(rect=(0,.05,1,1),h_pad=2)
fig.savefig('results/figure-6.jpg',dpi=400,pil_kwargs={'quality':93}); fig.savefig('results/figure-6.png',dpi=220)
