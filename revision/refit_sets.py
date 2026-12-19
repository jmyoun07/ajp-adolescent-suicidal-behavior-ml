"""Refit the selected models of every predictor set (40, 38, 28, 21) with the stored hyperparameters and evaluate KYRBS test data and YRBSS
with original codes and with response codes matched to KYRBS. Stratified cluster bootstrap (design.py). Usage: refit_sets.py <raw data folder> <B>"""
import joblib
from common import *
import design as DZ
import match_yrbss as H
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
PK=Path(sys.argv[1]); B=int(sys.argv[2])
SETS={'40':('01_primary_results',None),'38':('02_sensitivity_analyses/38predictors_excluding_M_SAD_M_STR','kyrbs2020_2024_38predictor_list_excluding_depression_stress.csv'),'28':('02_sensitivity_analyses/28predictors_direct_derived_proxy','kyrbs2020_2024_28predictor_list.csv'),'21':('02_sensitivity_analyses/21predictors_direct_derived','kyrbs2020_2024_21predictor_list.csv')}
d,w,m,s=load_kyrbs(); yo=load_yrbss(); q=H.raw(R); ver={'original':yo,'matched':H.match(yo,q,'lower'),'matched_higher':H.match(yo,q,'upper')}
XK=K.clean_x_for_model(d[PREDS]); XY={k:K.clean_x_for_model(v[PREDS]) for k,v in ver.items()}
c=(yo.sui_pattern_inconsistent==0).to_numpy(); yi=np.flatnonzero(c); wy=K.normalized_weight(yo.W)[yi]; st=yo.sui_stage_highest.fillna(-1).astype(int).to_numpy()[yi]; cy=__import__('design').ylab(yo)[yi]
tst=s['test']; sk=d.sui_stage_highest.to_numpy()[tst]; wk=w[tst]; ck=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy()[tst]
def wauc(y,p,wt):
    o=np.argsort(p,kind='mergesort'); y,p,wt=y[o],p[o],wt[o]; e=np.r_[np.flatnonzero(np.diff(p)),len(p)-1]; cp=np.cumsum(wt*y)[e]; cn=np.cumsum(wt*(1-y))[e]; tp=np.diff(np.r_[0,cp]); fn=np.diff(np.r_[0,cn])
    TP=cp[-1]-np.r_[0,cp[:-1]]; FP=cn[-1]-np.r_[0,cn[:-1]]; return np.sum(tp*(np.r_[0,cn[:-1]]+fn/2))/(cp[-1]*cn[-1]),np.sum(tp/cp[-1]*TP/np.maximum(TP+FP,1e-300))
def met(y,p,wt,th):
    f=p>=th; tp=(wt*y*f).sum(); fp=(wt*(1-y)*f).sum(); P=(wt*y).sum(); N=(wt*(1-y)).sum(); a,b=wauc(y,p,wt)
    return dict(auroc=a,auprc=b,sens=tp/P,spec=1-fp/N,f1=2*tp/(tp+fp+P),ppv=tp/(tp+fp) if tp+fp else np.nan,brier=(wt*(p-y)**2).sum()/wt.sum(),flag=(tp+fp)/(P+N),prev=P/(P+N),oe=P/(wt*p).sum())
def mult(cl,B):
    import design as DZ; return list(DZ.replicate(cl,B))
MK,MY=mult(ck,B),mult(cy,B); rows=[]; PP={}
for k,(fd,lst) in SETS.items():
    I=PK/fd/'kyrbs_internal'; HP=json.load(open(I/'best_hyperparameters.json')); bm=pd.read_csv(I/'best_model_by_transition.csv').set_index('transition'); L=PREDS if lst is None else pd.read_csv(PK/'04_metadata'/lst,encoding='utf-8-sig').iloc[:,0].tolist(); assert set(L)<=set(PREDS),set(L)-set(PREDS); L=[x for x in PREDS if x in L] if False else L; print(k,len(L))
    for j,t in enumerate(K.TRANSITIONS):
        if t.name not in bm.index: continue
        b=bm.loc[t.name]; mod=b.model; p=HP[f'{t.name}__{mod}']; th=float(b.test_threshold if 'test_threshold' in b else b.calibration_threshold)
        if k=='40': M=joblib.load(R/'results/staged_primary.joblib')[t.name[:2]]; pipe,sel,th=M['pipe'],M['sel'],M['thr_stored']
        else:
            sub=d.eval(t.subset_query).to_numpy(bool); g=np.flatnonzero(sub); Y=d.loc[sub].eval(t.positive_query).to_numpy(int); li={a:K.local_indices_from_master(g,v) for a,v in s.items()}
            Xs=XK.loc[sub].reset_index(drop=True); ws=w[sub]; sel=K.select_features_by_missingness(d.loc[sub,L].reset_index(drop=True).iloc[li['train']],L,p['missing_threshold']); tr=np.concatenate([li['train'],li['tuning_validation']]); fw=ws[tr]*K.weighted_class_factor(Y[tr],p['class_balance']); fw/=fw.mean()
            pipe=K.build_pipeline(mod,p,sel); pipe.fit(Xs.iloc[tr][sel],Y[tr],model__sample_weight=fw)
        for nm,X,S,W,MM in [('KYRBS',XK.iloc[tst],sk,wk,MK)]+[('YRBSS '+v,XY[v].iloc[yi],st,wy,MY) for v in ver]:
            r=S>=j; e=(S[r]>j).astype(float); pr=pipe.predict_proba(X.loc[r][sel])[:,1]; PP[f'{k}|{t.name[:2]}|{nm}']=pr; pt=met(e,pr,W[r],th); bs=pd.DataFrame([met(e,pr,W[r]*z[r],th) for z in MM]) if not(k in('38',) and j) else None
            for a,v in pt.items(): rows.append((k,t.name[:2],mod,nm,a,v,*(np.nanpercentile(bs[a],[2.5,97.5]) if bs is not None else (np.nan,np.nan)),int(r.sum()),int(e.sum()),th))
            print(k,t.name[:2],mod,nm,' '.join(f'{a} {v:.3f}' for a,v in pt.items()),flush=True)
        print('   published internal',' '.join(f'{a} {b["test_"+a]:.3f}' for a in('auroc','auprc','sensitivity','specificity','f1','brier')),flush=True)
pd.DataFrame(rows,columns=['set','stage','model','data','metric','est','lo','hi','n','events','threshold']).to_csv(R/'results/predictor_set_results.csv',index=False); np.savez_compressed(R/'results/predictor_set_scores.npz',st=st,w=wy,cl=cy,sk=sk,wk=wk,yi=yi,**PP)
