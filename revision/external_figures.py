"""Figs. 2 to 4 with both external analyses: 21 predictor models (principal) and 40 predictor models as developed. Needs results/predictor_set_scores.npz from refit_sets.py.
Usage: external_figures.py <raw data folder>"""
from common import *
import matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
PK=Path(sys.argv[1]); Z=np.load(R/'results/predictor_set_scores.npz'); st,w,sk,wk=Z['st'],Z['w'],Z['sk'],Z['wk']
kp=pd.read_csv(PK/'07_row_level_predictions_REVIEW_BEFORE_UPLOAD/kyrbs_internal_test_predictions.csv'); T=[('T1_ideation_vs_none','lightgbm'),('T2_plan_given_ideation','random_forest'),('T3_attempt_given_plan','xgboost')]
CI,CE,CD='#1f5aa6','#c8102e','#111111'; MC=dict(logistic_regression=('#8a8a8a','Logistic'),random_forest=('#2f9e7e','RF'),extra_trees=('#81b29a','Extra trees'),xgboost=('#d95f02','XGBoost'),lightgbm=(CI,'LightGBM'),catboost=('#8b5fbf','CatBoost'))
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False})
def bins(y,p,wt):
    b=pd.DataFrame(dict(y=y,p=p,w=wt)); b['b']=pd.qcut(b.p,10,duplicates='drop'); return np.array([[np.average(g_.p,weights=g_.w),np.average(g_.y,weights=g_.w)] for _,g_ in b.groupby('b',observed=True)])
def fin(ax,i):
    ax.set_xlim(-.02,1.02); ax.set_ylim(-.02,1.02); ax.tick_params(labelsize=7.3,length=2.2,width=.7); ax.grid(True,color='#f2f2f2',lw=.45); ax.set_axisbelow(True); ax.text(-.03,1.14,'ABC'[i],transform=ax.transAxes,fontsize=11,fontweight='bold',va='top')
    for s in ax.spines.values(): s.set_linewidth(.7)
src_=(R/'class_balance_checks.py').read_text(encoding='utf-8'); exec(src_[src_.index('def irls'):src_.index('ME=[')])     # irls and lg
def cali(y,p,wt): y=np.asarray(y,float); one=np.ones((len(y),1)); return irls(one,y,wt,lg(p))[0],irls(np.c_[one,lg(p)],y,wt)[1]     # calibration in the large and slope
mn=lambda v:f'{v:.2f}'.replace('-','\u2212')
cb=[]; cs=[]; EX=[('21',CE,(0,(4,1.6)),1.3,'YRBSS, 21 predictors'),('40',CD,(0,(1,1.2)),1.3,'YRBSS, 40 predictors')]
for kind,fn in(('roc','figure-3_v2'),('pr','figure-2_v2'),('cal','figure-5_v2')):
    f,A=plt.subplots(1,3,figsize=(7.4,3.2) if kind!='cal' else (7.6,3.1)); F=roc_curve if kind=='roc' else precision_recall_curve; xy=lambda o:(o[0],o[1]) if kind=="roc" else (o[1][o[1]>=.005],o[0][o[1]>=.005])   # recall below 0.005 is not drawn
    for i,(t,mod) in enumerate(T):
        a=A[i]; k=kp[kp.transition==t]; r=st>=i; e=(st[r]>i).astype(int); rk=sk>=i; ek=(sk[rk]>i).astype(int); z=k[k.model==mod]
        if kind=='cal':
            S=[('KYRBS, 21 predictors','KYRBS','21',CI,'-','o',bins(ek,Z[f'21|{t[:2]}|KYRBS'],wk[rk])),('KYRBS, 40 predictors','KYRBS','40',CI,(0,(2,1.4)),'o',bins(z.y_true.to_numpy(),z.predicted_probability.to_numpy(),z.survey_weight.to_numpy()))]+[(f'YRBSS, {s} predictors','YRBSS',s,CE,l,'s',bins(e,Z[f'{s}|{t[:2]}|YRBSS matched'],w[r])) for s,l in(('21','-'),('40',(0,(2,1.4))))]
            for lb,ds,s,co,ls,mk,B in S:
                a.plot(*B.T,marker=mk,ms=3.2,mew=.8,mec=co,mfc=co if s=='21' else 'white',lw=1.2,ls=ls,color=co,label=lb,zorder=4 if s=='21' else 3); cb+=[(t[:2],ds,s,n+1,*x) for n,x in enumerate(B)]
            V=[('KYRBS','21',cali(ek,Z[f'21|{t[:2]}|KYRBS'],wk[rk])),('KYRBS','40',cali(z.y_true,z.predicted_probability.to_numpy(),z.survey_weight.to_numpy()))]+[('YRBSS',s,cali(e,Z[f'{s}|{t[:2]}|YRBSS matched'],w[r])) for s in('21','40')]; cs+=[(t[:2],d_,s,*v) for d_,s,v in V]
            for x,h,c in((.50,'',None),(.83,'Intercept',0),(1.0,'Slope',1)):
                a.text(x,.285,h,fontsize=5.7,ha='right',va='center',color='#333333')
                for n,(d_,s,v) in enumerate(V): a.text(x if c is not None else .485,.225-.06*n,f'{d_}, {s}' if c is None else mn(v[c]),fontsize=5.7,ha='right' if c is not None else 'left',va='center',color='#333333')
            a.plot([0,1],[0,1],ls=(0,(1,2)),lw=.8,color='#a3a3a3',label='Ideal'); a.set_xlabel('Mean predicted risk',fontsize=8.5); a.set_ylabel('Observed event rate' if not i else '',fontsize=8.5)
        else:
            for n,(co,lb) in MC.items():
                q=k[k.model==n]; s=n==mod; a.plot(*xy(F(q.y_true,q.predicted_probability,sample_weight=q.survey_weight)),lw=1.2 if s else .55,alpha=.95 if s else .45,color=co,zorder=3 if s else 2)
            for s,co,ls,lw,lb in EX: a.plot(*xy(F(e,Z[f'{s}|{t[:2]}|YRBSS matched'],sample_weight=w[r])),lw=lw,color=co,ls=ls,label=lb,zorder=5 if s=='21' else 4)
            if kind=='roc': a.plot([0,1],[0,1],ls=(0,(1.5,1.5)),lw=.7,color='#a3a3a3',zorder=1)
            a.set_xlabel('False positive rate' if kind=='roc' else 'Recall',fontsize=8.5); a.set_ylabel(('True positive rate' if kind=='roc' else 'Precision') if not i else '',fontsize=8.5)
        fin(a,i)
    h,l=A[-1].get_legend_handles_labels()
    if kind!='cal': L=mpl.lines.Line2D; f.legend([L([],[],color=MC[n][0],lw=1) for n in MC]+[L([],[],color=co,ls=ls,lw=lw) for _,co,ls,lw,_ in EX],[MC[n][1] for n in MC]+[x[-1] for x in EX],loc='lower center',ncol=4,frameon=False,fontsize=7.6,handlelength=2.4,columnspacing=1.1); f.tight_layout(w_pad=1.2,pad=.6,rect=[0,.13,1,1])
    else: f.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=7.6,handlelength=2.6); f.tight_layout(w_pad=1.4,pad=.5,rect=[0,.13,1,1])
    f.savefig(R/f'results/{fn}.png',dpi=600,facecolor='white'); f.savefig(R/f'results/{fn}.jpg',dpi=600,facecolor='white',pil_kwargs={'quality':95}); plt.close(f)
pd.DataFrame(cb,columns=['stage','data','predictor_set','bin','mean_predicted','observed']).to_csv(R/'results/calibration_points_matched.csv',index=False)

pd.DataFrame(cs,columns=['stage','data','predictor_set','intercept','slope']).to_csv(R/'results/calibration_figure_values.csv',index=False)
