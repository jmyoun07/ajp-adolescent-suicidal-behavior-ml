"""Conventional comparators on the SAME master split, predictors, weights, search space and budget (80 trials x 6 algorithms).
 plan / attempt : direct binary classifier in the whole T1 population;  multi : flat four class classifier."""
import time,joblib,optuna,argparse
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
a=argparse.ArgumentParser(); a.add_argument('task'); a.add_argument('--trials',type=int,default=80); a.add_argument('--threads',type=int,default=4); A=a.parse_args()
d,w,m,s=load_kyrbs(); g=np.flatnonzero(m); X=K.clean_x_for_model(d[PREDS]).loc[m].reset_index(drop=True); Xm=d.loc[m,PREDS].reset_index(drop=True); ws=w[m]
st=d.sui_stage_highest.to_numpy()[m]; li={k:K.local_indices_from_master(g,v) for k,v in s.items()}
multi=A.task=='multi'; Y=st if multi else (st>={'plan':2,'attempt':3}[A.task]).astype(int)
# tuning subsample identical in size to T1; stratified on the four level stage
tt=K.stratified_limit_indices(li['train'],st,18000,11); tv=K.stratified_limit_indices(li['tuning_validation'],st,6000,17)
def cf(y,mode):
    if mode=='none': return np.ones(len(y))
    c=np.bincount(y).astype(float); f=(len(y)/(len(c)*c))[y]; f=np.sqrt(f) if mode=='sqrt_balanced' else f; return f/f.mean()
def mk(name,tr):
    mod=K.make_model(name,tr)
    if multi:
        if name=='logistic_regression': mod=LogisticRegression(C=tr.params['C'],solver='lbfgs',max_iter=500,random_state=K.RANDOM_SEED)
        elif name=='xgboost': mod.set_params(objective='multi:softprob',eval_metric='mlogloss')
        elif name=='lightgbm': mod.set_params(objective='multiclass')
        elif name=='catboost': mod.set_params(loss_function='MultiClass',eval_metric='MultiClass')
    if name=='catboost': mod.set_params(thread_count=A.threads)
    elif name!='logistic_regression': mod.set_params(n_jobs=A.threads)
    return mod
def cum(P): return np.stack([P[:,1:].sum(1),P[:,2:].sum(1),P[:,3]],1)
def score(y,P,wt):
    if not multi: return average_precision_score(y,P[:,1],sample_weight=wt)
    C=cum(P); return np.mean([average_precision_score(y>=k,C[:,k-1],sample_weight=wt) for k in(1,2,3)])
class Fix:
    def __init__(s,p): s.params=p
    def suggest_categorical(s,n,c): return s.params[n]
    def suggest_float(s,n,*a,**k): return s.params[n]
    def suggest_int(s,n,*a,**k): return int(s.params[n])
res={}
for name in ['logistic_regression','random_forest','extra_trees','xgboost','lightgbm','catboost']:
    t0=time.time(); errs=[]
    def obj(tr):
        c=K.suggest_common_params(tr); sel=K.select_features_by_missingness(Xm.iloc[li['train']],PREDS,c['missing_threshold'])
        try:
            p=Pipeline([('preprocess',K.make_preprocessor(sel,c['min_frequency'])),('model',mk(name,tr))]); fw=ws[tt]*cf(Y[tt],c['class_balance'])
            p.fit(X.iloc[tt][sel],Y[tt],model__sample_weight=fw/fw.mean()); v=score(Y[tv],p.predict_proba(X.iloc[tv][sel]),ws[tv]); return float(v) if np.isfinite(v) else 0.
        except Exception as e: errs.append(str(e)[:200]); return 0.
    S=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=K.RANDOM_SEED)); S.optimize(obj,n_trials=A.trials)
    res[name]=dict(val=S.best_value,params=dict(S.best_params)); print(A.task,name,f'{S.best_value:.4f} {time.time()-t0:.0f}s fails {len(errs)} {errs[:1]}',flush=True)
best=max(res,key=lambda k:res[k]['val']); tr=np.concatenate([li['train'],li['tuning_validation']])
def final(name):
    p=res[name]['params']; sel=K.select_features_by_missingness(Xm.iloc[li['train']],PREDS,p['missing_threshold'])
    P=Pipeline([('preprocess',K.make_preprocessor(sel,p['min_frequency'])),('model',mk(name,Fix(p)))]); fw=ws[tr]*cf(Y[tr],p['class_balance']); P.fit(X.iloc[tr][sel],Y[tr],model__sample_weight=fw/fw.mean()); return dict(pipe=P,sel=sel,model=name)
out={'search':res,'best':final(best),'logistic':final('logistic_regression')}; joblib.dump(out,R/f'results/comp_{A.task}.joblib'); print('DONE',A.task,best,flush=True)
