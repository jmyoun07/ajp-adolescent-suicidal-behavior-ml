"""Predictor set and algorithm varied separately (Reviewer 1, comment 11).
Every predictor set (40, 28, 21; 38 for T1) is crossed with all six algorithms. tuning 'own': hyperparameters tuned for that set and algorithm (80 trials);
tuning 'fixed': hyperparameters of the 40 predictor set reused. Thresholds maximize balanced accuracy in the KYRBS calibration split; the ten published models keep the published scores and thresholds (run refit_sets.py first). Paired cluster bootstrap.
Usage: algorithm_checks.py <raw data folder> fit          (run in several processes; each claims the next unfinished model)
       algorithm_checks.py <raw data folder> boot <B>"""
import os
from common import *
import design as DZ
import match_yrbss as H
PK=Path(sys.argv[1]); C=R/'results/algorithm_cells'; C.mkdir(exist_ok=True)
SETS={'40':('01_primary_results',None),'38':('02_sensitivity_analyses/38predictors_excluding_M_SAD_M_STR','kyrbs2020_2024_38predictor_list_excluding_depression_stress.csv'),'28':('02_sensitivity_analyses/28predictors_direct_derived_proxy','kyrbs2020_2024_28predictor_list.csv'),'21':('02_sensitivity_analyses/21predictors_direct_derived','kyrbs2020_2024_21predictor_list.csv')}
ALG=['random_forest','extra_trees','catboost','lightgbm','xgboost','logistic_regression']; T=['T1','T2','T3']
JOBS=[(t,k,a,h) for t in T for a in ALG for k in SETS for h in('own','fixed') if not(k=='38' and t!='T1') and not(k=='40' and h=='fixed')]
def fit():
    d,w,m,s=load_kyrbs(); y=H.match(load_yrbss(),H.raw(R),'lower'); XK,XY=(K.clean_x_for_model(x[PREDS]) for x in(d,y)); S=d.sui_stage_highest.to_numpy(); inc=np.flatnonzero((y.sui_pattern_inconsistent==0).to_numpy()); sy=y.sui_stage_highest.fillna(-1).astype(int).to_numpy()[inc]; wy=K.normalized_weight(y.W)[inc]
    dev=np.concatenate([s['train'],s['tuning_validation']]); NM={t.name[:2]:t.name for t in K.TRANSITIONS}
    HP={k:json.load(open(PK/v[0]/'kyrbs_internal/best_hyperparameters.json')) for k,v in SETS.items()}; LL={k:PREDS if v[1] is None else pd.read_csv(PK/'04_metadata'/v[1],encoding='utf-8-sig').iloc[:,0].tolist() for k,v in SETS.items()}
    if not (C/'frame.npz').exists(): np.savez(C/f'frame_{os.getpid()}.npz',sk=S[s['test']],wk=w[s['test']],ck=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy(str)[s['test']],sy=sy,wy=wy,cy=DZ.ylab(y)[inc]); os.replace(C/f'frame_{os.getpid()}.npz',C/'frame.npz')
    for t,k,a,h in JOBS:
        f=C/f'{t}_{k}_{a}_{h}.npz'
        try: os.close(os.open(str(f)+'.claim',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        j=T.index(t); p=HP[k if h=='own' else '40'][f'{NM[t]}__{a}']; ix=lambda v:v[S[v]>=j]; tr,ca,te=ix(dev),ix(s['calibration']),ix(s['test'])
        sel=K.select_features_by_missingness(d.loc[ix(s['train']),LL[k]].reset_index(drop=True),LL[k],p['missing_threshold']); Y=(S>j).astype(int); fw=w[tr]*K.weighted_class_factor(Y[tr],p['class_balance']); fw/=fw.mean()
        pipe=K.build_pipeline(a,p,sel); mo=pipe.steps[-1][1]
        if a!='logistic_regression': mo.set_params(**{'thread_count' if a=='catboost' else 'n_jobs':3})
        pipe.fit(XK.iloc[tr][sel],Y[tr],model__sample_weight=fw); pr=lambda X:pipe.predict_proba(X[sel])[:,1]
        th=K.optimize_threshold_balanced_accuracy(Y[ca],pr(XK.iloc[ca]),w[ca])[0]
        np.savez(f,k=pr(XK.iloc[te]),y=pr(XY.iloc[inc[sy>=j]]),th=th,n=len(sel)); print(t,k,a,h,round(float(th),4),flush=True)
def wauc(y,p,wt):
    o=np.argsort(p,kind='mergesort'); y,p,wt=y[o],p[o],wt[o]; e=np.r_[np.flatnonzero(np.diff(p)),len(p)-1]; cp=np.cumsum(wt*y)[e]; cn=np.cumsum(wt*(1-y))[e]; tp=np.diff(np.r_[0,cp]); fn=np.diff(np.r_[0,cn])
    TP=cp[-1]-np.r_[0,cp[:-1]]; FP=cn[-1]-np.r_[0,cn[:-1]]; se=TP/cp[-1]; sp=1-FP/cn[-1]    # values for threshold p[e]
    return np.sum(tp*(np.r_[0,cn[:-1]]+fn/2))/(cp[-1]*cn[-1]),np.sum(tp/cp[-1]*TP/np.maximum(TP+FP,1e-300)),np.interp(-.8,-se,sp)
def met(e,p,wt,th): f=p>=th; a,b,c=wauc(e,p,wt); return a,b,(wt*e*f).sum()/(wt*e).sum(),(wt*(1-e)*~f).sum()/(wt*(1-e)).sum(),c
ME=['auroc','auprc','sens','spec','spec_at_sens80']
def stored():     # thresholds of the ten published models
    b={k:pd.read_csv(PK/v[0]/'kyrbs_internal/best_model_by_transition.csv') for k,v in SETS.items()}
    return {(x.transition[:2],k,x.model,'own'):float(x.calibration_threshold) for k,v in b.items() for x in v.itertuples() if (x.transition[:2],k,x.model,'own') in JOBS}
def cell(job,B):
    t,k,a,h=job; j=T.index(t); F=np.load(C/'frame.npz'); z=np.load(C/f'{t}_{k}_{a}_{h}.npz'); o={}; TH=stored().get(job,float(z['th'])); n_=int(z['n']); PP={q:z[q] for q in 'ky'}
    if job in stored():   # scores of the ten published models as used in Tables 3 and S24
        Q=np.load(R/'results/predictor_set_scores.npz'); assert np.array_equal(Q['st'],F['sy']) and np.array_equal(Q['sk'],F['sk']); PP={'k':Q[f'{k}|{t}|KYRBS'],'y':Q[f'{k}|{t}|YRBSS matched']}
    for ds,q,seed in(('KYRBS','k',1),('YRBSS','y',2)):
        st,wt,cl=F['s'+q],F['w'+q],F['c'+q]; r=st>=j; e=(st[r]>j).astype(float)
        o[ds]=np.array([met(e,PP[q],wt[r],TH)]+[met(e,PP[q],(wt*x_)[r],TH) for x_ in DZ.replicate(cl,B,seed)])
    o['GAP']=o['YRBSS']-o['KYRBS']; return job,o,TH,n_
def boot(B):
    from joblib import Parallel,delayed
    res=Parallel(n_jobs=13,batch_size=1)(delayed(cell)(x,B) for x in JOBS); O={r[0]:r[1] for r in res}; rows=[]; add=lambda kind,t,a,b,ds,v,**x:[rows.append((kind,t,a,b,ds,me,v[0,i],*np.percentile(v[1:,i],[2.5,97.5]))) for i,me in enumerate(ME)]
    pd.DataFrame([(*r[0],r[2],r[3]) for r in res],columns=['stage','set','algorithm','tuning','threshold','predictors']).to_csv(R/'results/algorithm_thresholds.csv',index=False)
    BM={k:pd.read_csv(PK/v[0]/'kyrbs_internal/best_model_by_transition.csv').assign(t=lambda x:x.transition.str[:2]).set_index('t').model.to_dict() for k,v in SETS.items()}
    for ds in('KYRBS','YRBSS','GAP'):
        for (t,k,a,h),o in O.items(): add('cell '+h,t,k,a,ds,o[ds])
        for t in T:
            G=lambda k,a,h='own':O[t,k,a,h][ds]
            for k1,k0 in(('28','40'),('21','40'),('21','28'))+((('38','40'),) if t=='T1' else ()):
                n=f'{k1} vs {k0}'; a0,a1=BM[k0][t],BM[k1][t]
                add('total',t,n,f'{a0} to {a1}',ds,G(k1,a1)-G(k0,a0))
                for a in ALG:
                    add('set effect own',t,n,a,ds,G(k1,a)-G(k0,a))
                    if k0=='40': add('set effect fixed',t,n,a,ds,G(k1,a,'fixed')-G(k0,a))
                    else: add('set effect fixed',t,n,a,ds,G(k1,a,'fixed')-G(k0,a,'fixed'))
                add('set effect own',t,n,'mean of six',ds,np.mean([G(k1,a)-G(k0,a) for a in ALG],0))
                P=(G(k1,a0)-G(k0,a0)+G(k1,a1)-G(k0,a1))/2; Q=(G(k0,a1)-G(k0,a0)+G(k1,a1)-G(k1,a0))/2; add('set component',t,n,f'{a0} to {a1}',ds,P); add('algorithm component',t,n,f'{a0} to {a1}',ds,Q)
    for t in T:
        for k in SETS:
            if (t,k,ALG[0],'own') in O:
                for ds in('KYRBS','YRBSS'): v=np.array([O[t,k,a,'own'][ds][0] for a in ALG]); [rows.append(('range of six',t,k,'',ds,me,np.ptp(v[:,i]),v[:,i].min(),v[:,i].max())) for i,me in enumerate(ME)]
    o=pd.DataFrame(rows,columns='kind stage set algorithm data metric est lo hi'.split()); o.to_csv(R/'results/algorithm_checks.csv',index=False); print(BM)
if __name__=='__main__': fit() if sys.argv[2]=='fit' else boot(int(sys.argv[3]))
