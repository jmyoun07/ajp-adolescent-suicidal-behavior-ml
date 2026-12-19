"""Stage specific SHAP values for the three selected models, with explicit checks. Usage: shap_stage.py [bootstrap resamples]
 rows: the stage risk set is built first and test rows are mapped to it; categories: same cleaning as in model fitting;
 XGBoost: contributions are computed on the sparse matrix, in which absent entries are missing values, as during fitting."""
import joblib,shap,xgboost as xgb
from common import *
import design as DZ
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
B=int(sys.argv[1]) if len(sys.argv)>1 else 1000; RP=10
d,w,m,s=load_kyrbs(); M=joblib.load(R/'results/staged_primary.joblib'); X=K.clean_x_for_model(d[PREDS]); raw=d[PREDS]; st=d.sui_stage_highest.to_numpy()
grp=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy(); pub=pd.read_csv(Path(sys.argv[2])/'raw data/07_row_level_predictions_REVIEW_BEFORE_UPLOAD/kyrbs_internal_test_predictions.csv')
def ov(n,sel): n=n.split('__',1)[-1].replace('missingindicator_','',1); return next((v for v in sorted(sel,key=len,reverse=True) if n==v or n.startswith(v+'_')),n)
def part(mod,Z): v=np.asarray(shap.TreeExplainer(mod).shap_values(Z,check_additivity=False)); return v[:,:,1] if v.ndim==3 else v
def contrib(mod,name,Zs):
    if name=='xgboost':
        c=mod.get_booster().predict(xgb.DMatrix(Zs),pred_contribs=True); return c[:,:-1],c[:,-1],mod.predict(Zs,output_margin=True)
    D=Zs.toarray(); e=np.ravel(shap.TreeExplainer(mod).expected_value)
    if name=='random_forest':
        n0=mod.n_jobs; mod.n_jobs=1; v=np.concatenate(joblib.Parallel(10)(joblib.delayed(part)(mod,D[i:i+60]) for i in range(0,len(D),60))); mod.n_jobs=n0; return v,np.full(len(D),e[-1]),mod.predict_proba(Zs)[:,1]
    return part(mod,D),np.full(len(D),e[-1]),mod.predict(Zs,raw_score=True)
imp=[];lev=[];chk=[];store={}
for k,t in enumerate(('T1','T2','T3')):
    b=M[t]; g=np.flatnonzero(m&(st>=k)); loc=K.local_indices_from_master(g,s['test']); rows=g[loc]; q=pub[(pub.transition.str[:2]==t)&(pub.model==b['model'])]
    assert np.array_equal(q.row_id.to_numpy(),loc) and np.array_equal(q.y_true.to_numpy(),(st[rows]>k).astype(int))
    pre=b['pipe'].named_steps['preprocess']; mod=b['pipe'].named_steps['model']; x=X.iloc[rows][b['sel']]; Zs=pre.transform(x); Zs=Zs.tocsr() if hasattr(Zs,'tocsr') else __import__('scipy.sparse',fromlist=['x']).csr_matrix(Zs)
    _,enc,cc=[z for z in pre.transformers_ if z[0]=='cat'][0]; cats=dict(zip(cc,enc.named_steps['onehot'].categories_)); unk=lambda Q:float(np.mean([~Q[c].map(lambda a:a in set(cats[c])).to_numpy(bool) for c in cc]))
    v,base,out=contrib(mod,b['model'],Zs); err=np.abs(v.sum(1)+base-out).max()
    g_=pd.Series([ov(n,b['sel']) for n in pre.get_feature_names_out()]); ix=g_.groupby(g_).indices; S=pd.DataFrame({c:v[:,ix[c]].sum(1) for c in b['sel']}); wt=w[rows]; y=(st[rows]>k)
    # the published procedure: local row numbers applied to the full file, uncleaned categories, dense matrix
    bad=loc; zb=pre.transform(raw.iloc[bad][b['sel']]); zb=zb.toarray() if hasattr(zb,'toarray') else np.asarray(zb)
    n_=min(len(bad),5000 if k==0 else 600 if k==1 else 1259); Sb=part(mod,zb[:n_]); Sb=pd.DataFrame({c:Sb[:,ix[c]].sum(1) for c in b['sel']})
    out_dense=None
    if b['model']=='xgboost': out_dense=float(np.abs(mod.predict_proba(Zs.toarray())[:,1]-mod.predict_proba(Zs)[:,1]).max())
    f=lambda Q:b['pipe'].predict_proba(Q)[:,1]; p0=f(x); a0=roc_auc_score(y,p0,sample_weight=wt); rng=np.random.default_rng(11); pi={}
    for c in b['sel']:
        dl=[]
        for r in range(RP): Q=x.copy(); Q[c]=x[c].to_numpy()[rng.permutation(len(x))]; dl.append(a0-roc_auc_score(y,f(Q),sample_weight=wt))
        pi[c]=(np.mean(dl),np.std(dl))
    A=S.abs().to_numpy(); mean=(wt[:,None]*A).sum(0)/wt.sum(); bs=[]
    for z_ in DZ.replicate(grp[rows],B): u=wt*z_; bs.append((u[:,None]*A).sum(0)/u.sum())
    lo,hi=np.percentile(bs,[2.5,97.5],axis=0); o=pd.DataFrame(dict(stage=t,model=b['model'],predictor=b['sel'],mean_abs_shap=mean,lo=lo,hi=hi,perm_auroc_drop=[pi[c][0] for c in b['sel']],perm_sd=[pi[c][1] for c in b['sel']],published_procedure=Sb.abs().mean().reindex(b['sel']).to_numpy()))
    o['rank']=o.mean_abs_shap.rank(ascending=False).astype(int); o['perm_rank']=o.perm_auroc_drop.rank(ascending=False).astype(int); o['published_procedure_rank']=o.published_procedure.rank(ascending=False).astype(int); o['share']=o.mean_abs_shap/o.mean_abs_shap.sum(); imp.append(o.sort_values('rank'))
    for c in cc:
        for a in sorted(x[c].unique()):
            z=(x[c]==a).to_numpy(); lev.append(dict(stage=t,predictor=c,category=a,n=int(z.sum()),pct=(wt*z).sum()/wt.sum(),event_rate=(wt*z*y).sum()/(wt*z).sum(),mean_shap=(wt*z*S[c]).sum()/(wt*z).sum(),sd_shap=float(S[c][z].std()) if z.sum()>1 else np.nan))
    sp=spearmanr(o.mean_abs_shap,o.perm_auroc_drop)[0]; sd=raw.M_SAD.to_numpy()
    chk.append(dict(stage=t,model=b['model'],n=len(rows),events=int(y.sum()),rows_in_risk_set_published=float(np.isin(bad,g).mean()),rows_in_risk_set_corrected=float(np.isin(rows,g).mean()),unseen_categories_published=unk(raw.iloc[bad][b['sel']]),unseen_categories_corrected=unk(x),additivity_error=float(err),prediction_error_dense=out_dense,sadness_share_published=float((sd[bad]==2).mean()),sadness_share_corrected=float((sd[rows]==2).mean()),
      sad_no_pub=float(Sb.M_SAD[sd[bad][:n_]==1].mean()),sad_yes_pub=float(Sb.M_SAD[sd[bad][:n_]==2].mean()),sad_no=float(S.M_SAD[sd[rows]==1].mean()),sad_yes=float(S.M_SAD[sd[rows]==2].mean()),spearman_perm=float(sp),auroc=float(a0)))
    store[t]=dict(S=S,raw=raw.iloc[rows].reset_index(drop=True),w=wt,y=y); print(chk[-1]); print(o.sort_values('rank').head(12)[['predictor','mean_abs_shap','lo','hi','share','perm_auroc_drop','perm_rank','published_procedure_rank']].round(4).to_string(),flush=True)
pd.concat(imp).to_csv(R/'results/shap_importance.csv',index=False); pd.DataFrame(lev).to_csv(R/'results/shap_by_category.csv',index=False); pd.DataFrame(chk).to_csv(R/'results/shap_checks.csv',index=False); joblib.dump(store,R/'results/shap_values.joblib')
