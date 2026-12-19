"""Calibration in YRBSS before and after recalibration with YRBSS data (Reviewer 2, comment 3). Logistic recalibration with five fold cross fitting by primary sampling unit, as in brier_checks.py.
Usage: country_figure.py <raw data folder> 0; refit_sets.py must be run first"""
from candidate_checks import *
from class_balance_checks import irls,lg as lgt
import matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False})
ex=lambda x:1/(1+np.exp(-x)); d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); Q=np.load(R/'results/predictor_set_scores.npz'); f,A=plt.subplots(2,3,figsize=(7.4,5.5)); mn=lambda v:f'{v:.2f}'.replace('-0.00','0.00').replace('-','\u2212'); out=[]
def bins(y,p,wt): b=pd.DataFrame(dict(y=y,p=p,w=wt)); b['b']=pd.qcut(b.p,10,duplicates='drop'); return np.array([[np.average(g.p,weights=g.w),np.average(g.y,weights=g.w)] for _,g in b.groupby('b',observed=True)])
for r_,k in enumerate(('21','40')):
    for j,t in enumerate(T):
        a=A[r_,j]; r=sy>=j; e=(sy[r]>j).astype(float); q=Q[f'{k}|{t}|YRBSS matched']; wt=wy[r]; cf=np.array([x.split('_')[1] for x in cy[r]]); u=np.random.default_rng(13).permutation(np.unique(cf)); fo=dict(zip(u,np.arange(len(u))%5)); fo=np.array([fo[c] for c in cf]); z=np.zeros(len(e)); one=lambda n:np.ones((n,1))
        for v in range(5): i,o=fo!=v,fo==v; b=irls(np.c_[one(i.sum()),lgt(q[i])],e[i],wt[i]); z[o]=ex(b[0]+b[1]*lgt(q[o]))
        a.plot([0,1],[0,1],ls=(0,(1,2)),lw=.8,color='#8a8a8a',label='Ideal')
        for n,(lb,p,co,ls,mk) in enumerate((('Korean model, before recalibration',q,'#c8102e',(0,(2,1.4)),'s'),('Korean model, recalibrated in YRBSS',z,'#1f5aa6','-','o'))):
            B=bins(e,p,wt); a.plot(*B.T,marker=mk,ms=3.6,mew=.9,mec=co,mfc='white' if not n else co,lw=1.3,ls=ls,color=co,label=lb); ic=irls(one(len(e)),e,wt,lgt(p))[0]; sl=irls(np.c_[one(len(e)),lgt(p)],e,wt)[1]; mm=np.average(e,weights=wt); sk=100*(1-np.average((p-e)**2,weights=wt)/(mm*(1-mm))); out+=[(k,t,lb,i+1,*x,ic,sl,sk) for i,x in enumerate(B)]
            for x,v in zip((.60,.80,1.0),(mn(ic),mn(sl),f'{sk:.1f}'.replace('-','\u2212'))): a.text(x,.16-.07*n,v,fontsize=6,ha='right',va='center',color='#333333')
            a.text(.28,.16-.07*n,('Before','After')[n],fontsize=6,va='center',color='#333333')
        for x,h in zip((.60,.80,1.0),('Intercept','Slope','Skill, %')): a.text(x,.23,h,fontsize=6,ha='right',va='center',color='#333333')
        a.set_xlim(-.02,1.02); a.set_ylim(-.02,1.02); a.tick_params(labelsize=7.3,length=2.2,width=.7); a.grid(True,color='#f2f2f2',lw=.45); a.set_axisbelow(True); a.set_title(('T1, ideation vs none','T2, plan among ideators','T3, attempt among planners')[j] if not r_ else '',fontsize=8.3); a.text(-.2,1.07,'ABCDEF'[3*r_+j],transform=a.transAxes,fontsize=11,fontweight='bold')
        if r_: a.set_xlabel('Mean predicted risk',fontsize=8.3)
        if not j: a.set_ylabel(f'{k} predictors\nObserved event proportion',fontsize=8.3)
h,l=A[0,0].get_legend_handles_labels(); f.legend(h[1:]+h[:1],l[1:]+l[:1],loc='lower center',ncol=3,frameon=False,fontsize=7.8); f.tight_layout(rect=[0,.045,1,1],w_pad=1,h_pad=1)
f.savefig(R/'results/figure-S2.jpg',dpi=600,facecolor='white',pil_kwargs={'quality':95}); f.savefig(R/'results/figure-S2.png',dpi=110,facecolor='white'); o=pd.DataFrame(out,columns='set stage probabilities bin mean_predicted observed intercept slope skill'.split()); o.to_csv(R/'results/country_calibration_points.csv',index=False); print(o.drop_duplicates(['set','stage','probabilities']).round(2).to_string())
b=pd.read_csv(R/'results/brier_checks.csv',dtype={'set':str}); print(b[(b.data=='YRBSS')&(b.kind=='value')&b.probabilities.isin(['original','YRBSS logistic recalibration'])&b.metric.isin(['intercept','slope','skill'])].pivot_table(index=['set','stage','probabilities'],columns='metric',values='est').round(3).to_string())
