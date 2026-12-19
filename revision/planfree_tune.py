"""Two stage framework without the plan item (Reviewer 2, comment 1). A1 ideation vs no ideation; A2 attempt among all ideators, with or without a plan.
Only an attempt reported without ideation is excluded. Same school split, weights, algorithms, search space, 80 trials, and selection rule as the primary models."""
import time,joblib,optuna,argparse
from common import *
from inclusive_tune import load_inclusive
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
optuna.logging.set_verbosity(optuna.logging.WARNING)
def tasks(x):
    i,a=(x[c].to_numpy(float) for c in('sui_ideation','sui_attempt')); ok=~np.isnan(i)&~np.isnan(a)&~((a==1)&(i==0))
    return {'A1':(ok,i==1),'A2':(ok&(i==1),a==1)}
def predictors(k): return PREDS if k=='40' else pd.read_csv(R/'metadata/kyrbs2020_2024_21predictor_list.csv',encoding='utf-8-sig').iloc[:,0].tolist()
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('task'); a.add_argument('set',choices=['40','21']); a.add_argument('--trials',type=int,default=80); a.add_argument('--threads',type=int,default=3); a.add_argument('--out',default='results'); A=a.parse_args(); PREDS=predictors(A.set)
    d,w,_,s,_=load_inclusive(); sub,Yg=tasks(d)[A.task]; g=np.flatnonzero(sub); Y=Yg[g].astype(int); X=K.clean_x_for_model(d[PREDS]).iloc[g].reset_index(drop=True); Xm=d.loc[sub,PREDS].reset_index(drop=True); ws=w[g]
    li={k:K.local_indices_from_master(g,v) for k,v in s.items()}; tt=K.stratified_limit_indices(li['train'],Y,18000,11); tv=K.stratified_limit_indices(li['tuning_validation'],Y,6000,17); print(A.task,A.set,{k:(len(v),int(Y[v].sum())) for k,v in li.items()},flush=True)
    class Fix:
        def __init__(s,p): s.params=p
        def suggest_categorical(s,n,c): return s.params[n]
        def suggest_float(s,n,*a,**k): return s.params[n]
        def suggest_int(s,n,*a,**k): return int(s.params[n])
    def build(name,tr,p):
        sel=K.select_features_by_missingness(Xm.iloc[li['train']],PREDS,p['missing_threshold']); mod=K.make_model(name,tr)
        if name=='catboost': mod.set_params(thread_count=A.threads)
        elif name!='logistic_regression': mod.set_params(n_jobs=A.threads)
        return sel,Pipeline([('preprocess',K.make_preprocessor(sel,p['min_frequency'])),('model',mod)])
    def fw(ix,mode): f=ws[ix]*K.weighted_class_factor(Y[ix],mode); return f/f.mean()
    res={}
    for name in ['logistic_regression','random_forest','extra_trees','xgboost','lightgbm','catboost']:
        t0=time.time(); errs=[]
        def obj(tr):
            c=K.suggest_common_params(tr)
            try:
                sel,p=build(name,tr,c); p.fit(X.iloc[tt][sel],Y[tt],model__sample_weight=fw(tt,c['class_balance'])); v=average_precision_score(Y[tv],p.predict_proba(X.iloc[tv][sel])[:,1],sample_weight=ws[tv]); return float(v) if np.isfinite(v) else 0.
            except Exception as e: errs.append(str(e)[:200]); return 0.
        S=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=K.RANDOM_SEED)); S.optimize(obj,n_trials=A.trials)
        res[name]=dict(val=S.best_value,params=dict(S.best_params)); print(A.task,A.set,name,f'{S.best_value:.4f} {time.time()-t0:.0f}s fails {len(errs)} {errs[:1]}',flush=True)
    best=max(res,key=lambda k:res[k]['val']); p=res[best]['params']; tr=np.concatenate([li['train'],li['tuning_validation']]); sel,P=build(best,Fix(p),p); P.fit(X.iloc[tr][sel],Y[tr],model__sample_weight=fw(tr,p['class_balance']))
    joblib.dump(dict(pipe=P,sel=sel,model=best,search=res),R/A.out/f'planfree_{A.task}_{A.set}.joblib'); print('DONE',A.task,A.set,best,flush=True)
