"""YRBSS subgroup performance, predictor distributions, calibration bins, and Figs. 2 to 4 with response codes matched to KYRBS.
The same functions are first run with the original codes to confirm agreement with the stored results. Usage: external_tables.py <raw data folder>"""
from common import *
import match_yrbss as H, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score,average_precision_score
PK=Path(sys.argv[1]); Z=np.load(R/'results/predictor_set_scores.npz'); TH=dict(T1=0.09614743619928279,T2=0.4924097564986978,T3=0.34670375227928163)
yo=load_yrbss(); q=H.raw(R); ym=H.match(yo,q,'lower'); c=(yo.sui_pattern_inconsistent==0).to_numpy(); yi=Z['yi']; st,w,cl=Z['st'],Z['w'],Z['cl']
Y=yo.iloc[yi].reset_index(drop=True); M=ym.iloc[yi].reset_index(drop=True)
# ---- subgroups
def m(y,p,wt,th):
    f=p>=th; tp=(wt*y*f).sum(); fp=(wt*(1-y)*f).sum(); a=(wt*y).sum(); b=(wt*(1-y)).sum(); return [roc_auc_score(y,p,sample_weight=wt),average_precision_score(y,p,sample_weight=wt),tp/a,1-fp/b,2*tp/(tp+fp+a)]
rows=[]; u,ix=np.unique(cl,return_inverse=True); g=np.random.default_rng(20261218); MU=[np.bincount(g.integers(0,len(u),len(u)),minlength=len(u))[ix] for _ in range(50)]
for ver in('original','matched'):
    for j,t in enumerate(('T1','T2','T3')):
        r=st>=j; p=np.full(len(st),np.nan); p[r]=Z[f'40|{t}|YRBSS {ver}']; e=(st>j).astype(int)
        for s,c_,L in(('Sex','SEX',((1,'Male'),(2,'Female'))),('GRADE','GRADE',tuple((k,f'Mapped grade {k}') for k in(3,4,5,6)))):
            for k,n in L:
                z=r&(Y[c_].to_numpy(float)==k); a=m(e[z],p[z],w[z],TH[t]); bs=[]
                for x in MU:
                    ww=w*x; v=z&(ww>0)
                    if len(set(e[v]))==2: bs.append(m(e[v],p[v],ww[v],TH[t]))
                lo,hi=np.percentile(bs,[2.5,97.5],axis=0); rows.append([ver,t,s,n,int(z.sum()),int(e[z].sum())]+sum([[a[i],lo[i],hi[i]] for i in range(5)],[]))
S=pd.DataFrame(rows,columns=['codes','stage','subgroup','level','n','events']+[f'{a}{b}' for a in('auroc','auprc','sens','spec','f1') for b in('','_lo','_hi')]); S.to_csv(R/'results/external_subgroups.csv',index=False)
pb=pd.read_csv(PK/'03_supplementary_tables/Supplementary_Table_S4_exploratory_subgroup_performance.csv',encoding='utf-8-sig'); pb=pb[pb.Dataset.str.startswith('YRBSS')].reset_index(drop=True); so=S[S.codes=='original'].reset_index(drop=True)
print('subgroup n equal',(pb.n==so.n).all(),(pb.Events==so.events).all())
for a,b in(('AUROC','auroc'),('AUPRC','auprc'),('Sensitivity','sens'),('Specificity','spec')):
    x=pb[[k for k in pb.columns if k.startswith(a)][0]].str.split(' ').str[0].astype(float); d_=(x-so[b]).abs(); print(a,'max abs difference T1/T2/T3',[round(d_[so.stage==t].max(),4) for t in('T1','T2','T3')])
# ---- distributions
d,wk,mk,_=load_kyrbs(); d=d[mk]; wk=K.normalized_weight(d.W)
S2=pd.read_csv(PK/'03_supplementary_tables/Supplementary_Table_S2_predictor_distribution_KYRBS_vs_YRBSS.csv',encoding='utf-8-sig').set_index('Predictor')
nm=lambda v:str(float(v)) if not isinstance(v,str) else v
def dist(x,wt): x=x.reset_index(drop=True); ok=x.notna().to_numpy(); s=pd.Series(wt[ok]).groupby(x[ok].map(nm).to_numpy()).sum(); return (s/s.sum()).sort_values(ascending=False),100*(1-ok.mean())
out=[]; VV=['AC_DAYS','AC_AMNT','AC_DRUNK','current_tobacco_type','WC_MN','PA_MSC','F_WAT','F_FRUIT','sweet_drink_freq','V_TRT']
for v in VV:
    k,_m=dist(d[v].map(lambda z:float(z) if pd.notna(z) else np.nan),wk)
    for ver,X in(('original',Y),('matched',M)):
        s,miss=dist(X[v].map(lambda z:float(z) if pd.notna(z) else np.nan),w); df=pd.concat([k,s],axis=1).fillna(0); dv=(df.iloc[:,0]-df.iloc[:,1]).abs().max(); sm='; '.join(f'{a}={100*b:.1f}%' for a,b in s.head(4).items()); out.append([v,ver,sm,miss,dv])
        if ver=='original': print(v,'stored:',S2.loc[v,'YRBSS summary'],S2.loc[v,'YRBSS missing %'],S2.loc[v,'Difference value'],'| again:',sm,round(miss,3),round(dv,3))
        else: print('    matched:',sm,round(miss,3),round(dv,3))
pd.DataFrame(out,columns=['predictor','codes','yrbss_summary','yrbss_missing_pct','difference']).to_csv(R/'results/external_distributions.csv',index=False)
for n,X in(('original',Y),('matched',M)): z=X.AC_DAYS.eq(9999); print('never drinker code',n,int(z.sum()),round(100*(w*z).sum()/w[X.AC_DAYS.notna()].sum(),1),'missing',round(100*X.AC_DAYS.isna().mean(),1))
# ---- figures
kp=pd.read_csv(PK/'07_row_level_predictions_REVIEW_BEFORE_UPLOAD/kyrbs_internal_test_predictions.csv'); T=[('T1_ideation_vs_none','lightgbm'),('T2_plan_given_ideation','random_forest'),('T3_attempt_given_plan','xgboost')]
CI,CE='#1f5aa6','#c94f24'; MC=dict(logistic_regression=('#414141','Logistic'),random_forest=('#2f9e7e','RF'),extra_trees=('#81b29a','Extra trees'),xgboost=('#d95f02','XGBoost'),lightgbm=(CI,'LightGBM'),catboost=('#8b5fbf','CatBoost'))
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False})
def bins(y,p,wt):
    b=pd.DataFrame(dict(y=y,p=p,w=wt)); b['b']=pd.qcut(b.p,10,duplicates='drop'); return np.array([[np.average(g_.p,weights=g_.w),np.average(g_.y,weights=g_.w)] for _,g_ in b.groupby('b',observed=True)])
old=pd.read_csv(PK/'01_primary_results/yrbss_external/external_validation_calibration_bins.csv',encoding='utf-8-sig'); old=old[old.probability=='proba_original']; cb=[]
def fin(ax,i):
    ax.set_xlim(-.02,1.02); ax.set_ylim(-.02,1.02); ax.tick_params(labelsize=7.3,length=2.2,width=.7); ax.grid(True,color='#f2f2f2',lw=.45); ax.set_axisbelow(True); ax.text(-.03,1.14,'ABC'[i],transform=ax.transAxes,fontsize=11,fontweight='bold',va='top')
    for s in ax.spines.values(): s.set_linewidth(.7)
for kind,fn in(('roc','figure-3_v2'),('pr','figure-2_v2'),('cal','figure-5_v2')):
    f,A=plt.subplots(1,3,figsize=(7.4,3.15) if kind!='cal' else (7.6,2.95))
    for i,(t,mod) in enumerate(T):
        a=A[i]; r=st>=i; e=(st[r]>i).astype(int); p=Z[f'40|{t[:2]}|YRBSS matched']; wt=w[r]; k=kp[kp.transition==t]
        if kind=='cal':
            z=k[k.model==mod]; B=bins(z.y_true.to_numpy(),z.predicted_probability.to_numpy(),z.survey_weight.to_numpy()); E=bins(e,p,wt); O=bins(e,Z[f'40|{t[:2]}|YRBSS original'],wt); print('calibration bins versus stored',t[:2],np.abs(O-old[old.transition==t][['mean_predicted','observed']].to_numpy()).max().round(4)); cb+=[(t[:2],'KYRBS',n+1,*x) for n,x in enumerate(B)]+[(t[:2],'YRBSS',n+1,*x) for n,x in enumerate(E)]
            a.plot(*B.T,marker='o',ms=3.2,mew=0,lw=1.2,color=CI,label='KYRBS',zorder=3); a.plot(*E.T,marker='s',ms=3.2,mew=0,lw=1.2,color=CE,label='YRBSS',zorder=3); a.plot([0,1],[0,1],ls=(0,(1.5,1.5)),lw=.8,color='#a3a3a3',label='Ideal'); a.set_xlabel('Mean predicted risk',fontsize=8.5); a.set_ylabel('Observed event rate' if not i else '',fontsize=8.5)
        else:
            for n,(co,lb) in MC.items():
                z=k[k.model==n]; s=n==mod; o=(roc_curve if kind=='roc' else precision_recall_curve)(z.y_true,z.predicted_probability,sample_weight=z.survey_weight); x,y=(o[0],o[1]) if kind=='roc' else (o[1],o[0]); a.plot(x,y,lw=1. if s else .55,alpha=.9 if s else .42,color=co,label=lb,zorder=3 if s else 2)
            o=(roc_curve if kind=='roc' else precision_recall_curve)(e,p,sample_weight=wt); x,y=(o[0],o[1]) if kind=='roc' else (o[1],o[0]); a.plot(x,y,lw=1.1,color=CE,ls=(0,(4,2)),label='YRBSS selected',zorder=4)
            if kind=='roc': a.plot([0,1],[0,1],ls=(0,(1.5,1.5)),lw=.7,color='#a3a3a3',zorder=1)
            a.set_xlabel('False positive rate' if kind=='roc' else 'Recall',fontsize=8.5); a.set_ylabel(('True positive rate' if kind=='roc' else 'Precision') if not i else '',fontsize=8.5)
        fin(a,i)
    h,l=A[-1].get_legend_handles_labels(); 
    if kind=='pr' or kind=='roc':
        L=[mpl.lines.Line2D([],[],color=MC[n][0],lw=1) for n in MC]+[h[-1]]; f.legend(L,[MC[n][1] for n in MC]+['YRBSS selected'],loc='lower center',ncol=4,frameon=False,fontsize=7.6,handlelength=1.6,columnspacing=1.1); f.tight_layout(w_pad=1.2,pad=.6,rect=[0,.13,1,1])
    else: f.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=7.6,handlelength=1.6); f.tight_layout(w_pad=1.4,pad=.5,rect=[0,.08,1,1])
    f.savefig(R/f'results/{fn}.png',dpi=600,facecolor='white'); f.savefig(R/f'results/{fn}.jpg',dpi=600,facecolor='white',pil_kwargs={'quality':95}); plt.close(f)
pd.DataFrame(cb,columns=['stage','data','bin','mean_predicted','observed']).to_csv(R/'results/calibration_points_matched.csv',index=False)
