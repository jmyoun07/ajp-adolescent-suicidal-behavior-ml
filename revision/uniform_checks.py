"""One algorithm for all three stages compared with the algorithm selected at each stage (Reviewer 2, comment 2).
Usage: uniform_checks.py <raw data folder> boot <B>   selection of one algorithm by mean tuning AUPRC, stage and integrated performance (run candidate_checks.py first)
       uniform_checks.py <raw data folder> shap <B>   SHAP values of all six algorithms at every stage, 40 predictors"""
import sys; MODE,B=sys.argv[2],int(sys.argv[3])
src0=open('candidate_checks.py',encoding='utf-8').read(); exec(src0[:src0.index("if __name__==")].replace('Path(__file__)','Path("candidate_checks.py").resolve()'))
import joblib
from joblib import Parallel,delayed
from scipy.stats import spearmanr
d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); ca,te=s['calibration'],s['test']; ci=lambda v:(v[0],*np.percentile(v[1:],[2.5,97.5])); BA={k:[BM[k].model[t] for t in T] for k in SETS}
def job(e,ps,wt,Z):      # replicate x model x (auroc, auprc, brier)
    return np.array([[(*wauc(e,p,x)[:2],(x*(p-e)**2).sum()/x.sum()) for p in ps] for x in [wt]+[wt*z for z in Z]])
def job2(e,ps,ths,wt,Z): return np.array([[((x*e*(p>=h)).sum()/(x*e).sum(),(x*(1-e)*(p<h)).sum()/(x*(1-e)).sum(),wauc(e,p,x)[2]) for p,h in zip(ps,ths)] for x in [wt]+[wt*z for z in Z]])
def boot():
    G={(t,k,a):dict(np.load(C/f'{t}_{k}_{a}.npz')) for t in T for k in SETS for a in ALG}; Q=np.load(R/'results/predictor_set_scores.npz'); TH=pd.read_csv(R/'results/algorithm_thresholds.csv',dtype={'set':str}); TH=TH[TH.tuning=='own'].set_index(['stage','set','algorithm']).threshold
    # selection: mean tuning AUPRC over the three stages
    tv=s['tuning_validation']; Z=list(DZ.replicate(ck[tv],B,3,frame='KYRBS tuning_validation')); pos=np.full(len(S),-1); pos[tv]=np.arange(len(tv)); rows=[]
    for k in SETS:
        V=[]
        for j,t in enumerate(T):
            i0=G[t,k,LR]['ti']; e=(S[i0]>j).astype(float); V.append([[wauc(e,G[t,k,a]['tune'],w[i0]*z)[1] for a in ALG] for z in [np.ones(len(tv))]+Z for z in [z[pos[i0]]]])
        V=np.array(V); mv=V.mean(0); st_=np.array([[SUM[k].best_tuning_validation_auprc[t,a] for a in ALG] for t in T]); rk=(-st_).argsort(1).argsort(1)+1; win=np.bincount(mv[1:].argmax(1),minlength=6)/B; b=st_.mean(0).argmax(); own=V[[0,1,2],:,[ALG.index(a) for a in BA[k]]].mean(0)
        for n,a in enumerate(ALG): rows.append((k,a,*st_[:,n],st_[:,n].mean(),rk[:,n].mean(),n==b,win[n],*ci(mv[:,n]-mv[:,b])))
    z=pd.DataFrame(rows,columns='set algorithm T1 T2 T3 mean_auprc mean_rank best_uniform first_share diff_best lo hi'.split()); z.to_csv(R/'results/uniform_selection.csv',index=False); print(z.round(4).to_string()); UN={k:z[(z.set==k)&z.best_uniform].algorithm.iloc[0] for k in SETS}
    SP={'40':joblib.load(R/'results/staged_primary.joblib'),'21':joblib.load(R.parent/'repo21/results/staged_primary.joblib')}
    for k in SETS:
        for t in T: a=BM[k].model[t]; b=SP[k][t]; pr=lambda X:b['pipe'].predict_proba(X[b['sel']])[:,1]; G[t,k,a].update(cal=pr(XK.iloc[ca]),k=pr(XK.iloc[te]),y=pr(XY))
    D={'KYRBS':('k',S[te],w[te],ck[te],1),'YRBSS':('y',sy,wy,cy,2)}; ZZ={x:list(DZ.replicate(v[3],B,v[4])) for x,v in D.items()}; J=[];L=[]
    for k in SETS:
        for ds,(q,st,wt,cl,_) in D.items():
            P={a:[] for a in ALG+['selected']}
            for j,t in enumerate(T):
                r=st>=j; rc=S[ca]>=j; e=(st[r]>j).astype(float); ps,hs=[],[]
                for a in ALG+['selected']:
                    aa=BM[k].model[t] if a=='selected' else a; g=G[t,k,aa]; P[a].append(platt(g['cal'][rc],(S[ca][rc]>j).astype(int),w[ca][rc])(g[q])); sel=aa==BM[k].model[t]
                    ps.append(Q[f'{k}|{t}|'+('KYRBS' if ds=='KYRBS' else 'YRBSS matched')] if sel else g[q][r]); hs.append(float(BM[k].calibration_threshold[t]) if sel else float(TH[t,k,aa]))
                J+=[(job,e,ps,wt[r],[z[r] for z in ZZ[ds]]),(job2,e,ps,hs,wt[r],[z[r] for z in ZZ[ds]])]; L+=[(k,ds,t,('auroc','auprc','brier_raw')),(k,ds,t,('sens','spec','spec_at_sens80'))]
            for j,ep in enumerate(('ideation','plan or attempt','attempt')): J.append((job,(st>j).astype(float),[np.prod(P[a][:j+1],0) for a in ALG+['selected']],wt,ZZ[ds])); L.append((k,ds,ep,('auroc','auprc','brier')))
    res=Parallel(n_jobs=12,batch_size=1)(delayed(x[0])(*x[1:]) for x in J); rows=[]
    for (k,ds,t,ms),o in zip(L,res):
        for i,me in enumerate(ms):
            for n,a in enumerate(ALG+['selected']):
                rows.append((k,ds,t,a,'value',me,*ci(o[:,n,i])))
                if a!='selected': rows.append((k,ds,t,a,'minus selected',me,*ci(o[:,n,i]-o[:,6,i])))
    z=pd.DataFrame(rows,columns='set data target algorithm quantity metric est lo hi'.split()); z['best_uniform']=[UN[k]==a for k,a in zip(z.set,z.algorithm)]; z.to_csv(R/'results/uniform_performance.csv',index=False)
    print(z[z.best_uniform&z.metric.isin(['auroc','auprc','spec','brier'])].round(3).to_string())
def part(mod,Z): import shap; v=np.asarray(shap.TreeExplainer(mod).shap_values(Z,check_additivity=False)); return v[:,:,1] if v.ndim==3 else v
def shap_all():
    import xgboost as xgb,catboost,time,scipy.sparse as sp
    SP=joblib.load(R/'results/staged_primary.joblib'); dev=np.concatenate([s['train'],s['tuning_validation']]); Y_=lambda j:(S>j).astype(int); rows=[]; st={}; chk=[]
    for j,t in enumerate(T):
        r0=te[S[te]>=j]
        for a in ALG:
            t0=time.time(); p=HP['40'][f'{NM[t]}__{a}']; ix=lambda v:v[S[v]>=j]; Y=Y_(j); sel=K.select_features_by_missingness(d.loc[ix(s['train']),PREDS].reset_index(drop=True),PREDS,p['missing_threshold']); tr=ix(dev)
            if a==BM['40'].model[t]: q=SP[t]['pipe']; sel=SP[t]['sel']
            else: fw=w[tr]*K.weighted_class_factor(Y[tr],p['class_balance']); fw/=fw.mean(); q=make(a,p,sel); q.fit(XK.iloc[tr][sel],Y[tr],model__sample_weight=fw)
            r=r0 if a not in('random_forest','extra_trees') or len(r0)<=5000 else np.sort(np.random.default_rng(1).choice(r0,5000,replace=False))
            pre,mo=q.steps[0][1],q.steps[-1][1]; Z=sp.csr_matrix(pre.transform(XK.iloc[r][sel])); X=Z.toarray()
            if a==LR: V=mo.coef_[0]*(X-X.mean(0)); out=V.sum(1)
            elif a=='xgboost': c=mo.get_booster().predict(xgb.DMatrix(Z),pred_contribs=True); V=c[:,:-1]; out=mo.predict(Z,output_margin=True)-c[:,-1]
            elif a=='lightgbm': c=np.asarray(mo.predict(X,pred_contrib=True)); V=c[:,:-1]; out=mo.predict(X,raw_score=True)-c[:,-1]
            elif a=='catboost': c=mo.get_feature_importance(catboost.Pool(X),type='ShapValues'); V=c[:,:-1]; out=mo.predict(X,prediction_type='RawFormulaVal')-c[:,-1]
            else:
                import shap; n0=mo.n_jobs; mo.n_jobs=1; V=np.concatenate(Parallel(12)(delayed(part)(mo,X[i:i+50]) for i in range(0,len(X),50))); out=mo.predict_proba(X)[:,1]-np.ravel(shap.TreeExplainer(mo).expected_value)[-1]; mo.n_jobs=n0
            ov=lambda n:next(v for v in sorted(sel,key=len,reverse=True) if (lambda z:z==v or z.startswith(v+'_'))(n.split('__',1)[-1].replace('missingindicator_','',1)))
            g=pd.Series([ov(n) for n in pre.get_feature_names_out()]); A=np.stack([np.abs(V[:,(g==c).to_numpy()].sum(1)) if c in sel else np.zeros(len(r)) for c in PREDS],1); st[t,a]=(r,A); chk.append((t,a,len(r),len(sel),float(np.abs(V.sum(1)-out).max()))); print(chk[-1],round(time.time()-t0),flush=True)
    pd.DataFrame(chk,columns='stage algorithm n predictors additivity_error'.split()).to_csv(R/'results/uniform_shap_checks.csv',index=False)
    joblib.dump(st,R/'results/uniform_shap.joblib')
def shap_sum():
    st=joblib.load(R/'results/uniform_shap.joblib'); full=te; pos=np.full(len(S),-1); pos[full]=np.arange(len(full)); Z=[np.ones(len(full))]+list(DZ.replicate(ck[full],B,4)); M={}
    for (t,a),(r,A) in st.items(): x=np.array([(w[r]*z[pos[r]])@A/(w[r]*z[pos[r]]).sum() for z in Z]); M[t,a]=x/x.sum(1,keepdims=True)
    rows=[]
    for (t,a),x in M.items():
        rk=pd.Series(x[0]).rank(ascending=False,method='min').astype(int)
        for i,c in enumerate(PREDS): rows.append((t,a,c,*ci(x[:,i]),rk[i]))
    z=pd.DataFrame(rows,columns='stage algorithm predictor share lo hi rank'.split()); z.to_csv(R/'results/uniform_shap_importance.csv',index=False)
    H_=[PREDS.index(c) for c in('M_SAD','M_LON','M_STR')]; sr=lambda a,b:spearmanr(a,b)[0]; ov=lambda a,b:len(set(np.argsort(-a)[:10])&set(np.argsort(-b)[:10])); o=[]
    A7={a:(a,a,a) for a in ALG}; A7['selected']=tuple(BA['40'])
    for n,v in A7.items():
        h=[M[t,a][:,H_].sum(1) for t,a in zip(T,v)]
        for t,x in zip(T,h): o.append(('distress share',n,t,*ci(x)))
        for i,j in((0,1),(0,2),(1,2)): o.append(('distress share difference',n,f'{T[i]} minus {T[j]}',*ci(h[i]-h[j]))); a,b=M[T[i],v[i]],M[T[j],v[j]]; o.append(('spearman between stages',n,f'{T[i]} and {T[j]}',*ci(np.array([sr(x,y) for x,y in zip(a,b)])))); o.append(('top ten shared between stages',n,f'{T[i]} and {T[j]}',ov(a[0],b[0]),np.nan,np.nan))
    for t in T:
        for a,b in((a,b) for i,a in enumerate(ALG) for b in ALG[i+1:]): x,y=M[t,a],M[t,b]; o.append(('spearman between algorithms',f'{a} and {b}',t,sr(x[0],y[0]),np.nan,np.nan)); o.append(('top ten shared between algorithms',f'{a} and {b}',t,ov(x[0],y[0]),np.nan,np.nan))
    o=pd.DataFrame(o,columns='quantity algorithm target est lo hi'.split()); o.to_csv(R/'results/uniform_shap_comparison.csv',index=False); print(o.round(3).to_string()); print(z[z['rank']<=8].pivot_table(index=['stage','rank'],columns='algorithm',values='predictor',aggfunc='first').to_string())
if MODE=='boot': boot()
if MODE=='shap': shap_all(); shap_sum()
if MODE=='sum': shap_sum()
