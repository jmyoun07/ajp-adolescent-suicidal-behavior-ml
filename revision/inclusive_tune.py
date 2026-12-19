"""Hierarchy inclusive redevelopment: nobody is excluded for the pattern of suicide responses.
Same school cluster split, 40 predictors, weights, six algorithms, search space, 80 trials, selection rule as the primary models.
 I1 any ideation, plan, or attempt vs none (everyone); I2 plan or attempt among adolescents with any response
 I3 attempt among adolescents with a plan or an attempt; IA attempt among all ideators; IU attempt among ideators without a plan"""
import time,joblib,optuna,argparse
from common import *
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
optuna.logging.set_verbosity(optuna.logging.WARNING)
def load_inclusive():
    d,w,m,s=load_kyrbs(); g=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy()
    sp=np.full(len(d),'',object)
    for k,v in s.items(): sp[np.isin(g,np.unique(g[v]))]=k
    assert (sp!='').all() and all(set(v)<=set(np.flatnonzero(sp==k)) for k,v in s.items())
    return d,w,m,{k:np.flatnonzero(sp==k) for k in s},g
def tasks(x):
    i,p,a=(x[c].to_numpy(float)==1 for c in('sui_ideation','sui_plan','sui_attempt')); al=np.ones(len(x),bool)
    return {'I1':(al,i|p|a),'I2':(i|p|a,p|a),'I3':(p|a,a),'IA':(i,a),'IU':(i&~p,a)}
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('task'); a.add_argument('--trials',type=int,default=80); a.add_argument('--threads',type=int,default=3); a.add_argument('--out',default='results'); A=a.parse_args()
    d,w,_,s,_=load_inclusive(); sub,Yg=tasks(d)[A.task]; g=np.flatnonzero(sub); Y=Yg[g].astype(int); X=K.clean_x_for_model(d[PREDS]).iloc[g].reset_index(drop=True); Xm=d.loc[sub,PREDS].reset_index(drop=True); ws=w[g]
    li={k:K.local_indices_from_master(g,v) for k,v in s.items()}; tt=K.stratified_limit_indices(li['train'],Y,18000,11); tv=K.stratified_limit_indices(li['tuning_validation'],Y,6000,17); print(A.task,{k:(len(v),int(Y[v].sum())) for k,v in li.items()},flush=True)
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
        res[name]=dict(val=S.best_value,params=dict(S.best_params)); print(A.task,name,f'{S.best_value:.4f} {time.time()-t0:.0f}s fails {len(errs)} {errs[:1]}',flush=True)
    best=max(res,key=lambda k:res[k]['val']); p=res[best]['params']; tr=np.concatenate([li['train'],li['tuning_validation']]); sel,P=build(best,Fix(p),p); P.fit(X.iloc[tr][sel],Y[tr],model__sample_weight=fw(tr,p['class_balance']))
    joblib.dump(dict(pipe=P,sel=sel,model=best,search=res),R/A.out/f'incl_{A.task}.joblib'); print('DONE',A.task,best,flush=True)
