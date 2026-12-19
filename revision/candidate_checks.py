"""All six candidate algorithms, logistic regression as the reference, stability of the selection rule, and SHAP for logistic regression (Reviewer 1, comment 15).
Usage: candidate_checks.py <raw data folder> fit        (run in several processes; each claims the next unfinished model)
       candidate_checks.py <raw data folder> boot <B>   (refit_sets.py, evaluate.py, shap_stage.py, and algorithm_checks.py must be run first)"""
import os
from common import *
import design as DZ
import match_yrbss as H
PK=Path(sys.argv[1]); C=R/'results/candidate_cells'; C.mkdir(exist_ok=True); OC=R/'results/algorithm_cells'
src=(R/'algorithm_checks.py').read_text(encoding='utf-8'); exec(src[src.index('SETS='):src.index('ALG=')]); exec(src[src.index('def wauc'):src.index('def met(')])
SETS={k:SETS[k] for k in('40','21')}; ALG=['logistic_regression','random_forest','extra_trees','xgboost','lightgbm','catboost']; T=['T1','T2','T3']; LR='logistic_regression'
NM={t.name[:2]:t.name for t in K.TRANSITIONS}; HP={k:json.load(open(PK/v[0]/'kyrbs_internal/best_hyperparameters.json')) for k,v in SETS.items()}; BM={k:pd.read_csv(PK/v[0]/'kyrbs_internal/best_model_by_transition.csv').assign(t=lambda x:x.transition.str[:2]).set_index('t') for k,v in SETS.items()}
LL={k:PREDS if v[1] is None else pd.read_csv(PK/'04_metadata'/v[1],encoding='utf-8-sig').iloc[:,0].tolist() for k,v in SETS.items()}; SUM={k:pd.read_csv(PK/v[0]/'kyrbs_internal/model_performance_summary.csv').assign(t=lambda x:x.transition.str[:2]).set_index(['t','model']) for k,v in SETS.items()}
def data():
    d,w,m,s=load_kyrbs(); y=H.match(load_yrbss(),H.raw(R),'lower'); inc=np.flatnonzero((y.sui_pattern_inconsistent==0).to_numpy()); XK,XY=(K.clean_x_for_model(x[PREDS]) for x in(d,y))
    return d,w,m,s,XK,d.sui_stage_highest.to_numpy(),XY.iloc[inc],y.sui_stage_highest.fillna(-1).astype(int).to_numpy()[inc],K.normalized_weight(y.W)[inc],DZ.ylab(y)[inc],(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy(str)
def make(a,p,sel):
    q=K.build_pipeline(a,p,sel)
    if a!=LR: q.steps[-1][1].set_params(**{'thread_count' if a=='catboost' else 'n_jobs':3})
    return q
def tune_ix(S,m,s,j):     # tuning subsets of the original study (local row numbers of the stage population)
    g=np.flatnonzero(m&(S>=j)); Y=(S[g]>j).astype(int); li={a:K.local_indices_from_master(g,s[a]) for a in('train','tuning_validation')}
    return g[K.stratified_limit_indices(li['train'],Y,18000,seed_offset=11)],g[K.stratified_limit_indices(li['tuning_validation'],Y,6000,seed_offset=17)]
def fit():
    d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); dev=np.concatenate([s['train'],s['tuning_validation']])
    for j,t in enumerate(T):
        for k in SETS:
            for a in ALG:
                f=C/f'{t}_{k}_{a}.npz'
                try: os.close(os.open(str(f)+'.claim',os.O_CREAT|os.O_EXCL))
                except FileExistsError: continue
                p=HP[k][f'{NM[t]}__{a}']; ix=lambda v:v[S[v]>=j]; Y=(S>j).astype(int); sel=K.select_features_by_missingness(d.loc[ix(s['train']),LL[k]].reset_index(drop=True),LL[k],p['missing_threshold'])
                def go(tr):
                    fw=w[tr]*K.weighted_class_factor(Y[tr],p['class_balance']); fw/=fw.mean(); q=make(a,p,sel); q.fit(XK.iloc[tr][sel],Y[tr],model__sample_weight=fw); return q
                q=go(ix(dev)); pr=lambda q,X:q.predict_proba(X[sel])[:,1]; a1,a2=tune_ix(S,m,s,j); u=go(a1); ex={}
                if a==LR and k=='40':
                    import shap; r=ix(s['test']); pre,mo=q.steps[0][1],q.steps[-1][1]; Z=pre.transform(XK.iloc[r][sel]); Z=Z.toarray() if hasattr(Z,'toarray') else np.asarray(Z); V=np.asarray(shap.LinearExplainer(mo,shap.maskers.Independent(Z,max_samples=len(Z))).shap_values(Z)); cf=mo.coef_[0]*(Z-Z.mean(0)); assert np.abs(V-cf).max()<1e-6
                    ov=lambda n:next(v for v in sorted(sel,key=len,reverse=True) if (lambda z:z==v or z.startswith(v+'_'))(n.split('__',1)[-1].replace('missingindicator_','',1)))
                    g=pd.Series([ov(n) for n in pre.get_feature_names_out()]); ex=dict(sv=np.stack([V[:,(g==c).to_numpy()].sum(1) for c in sel],1),names=np.array(sel,dtype=str),nz=int((np.abs(mo.coef_[0])>1e-8).sum()),nc=Z.shape[1],sad=d.M_SAD.to_numpy(float)[r])
                np.savez(f,cal=pr(q,XK.iloc[s['calibration']]),k=pr(q,XK.iloc[s['test']]),y=pr(q,XY),tune=pr(u,XK.iloc[a2]),ti=a2,**ex); print(t,k,a,flush=True)
lg=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
def platt(p,y,wt):
    from sklearn.linear_model import LogisticRegression
    l=LogisticRegression(C=np.inf,max_iter=1000).fit(lg(p).reshape(-1,1),y,sample_weight=wt); return lambda q:l.predict_proba(lg(q).reshape(-1,1))[:,1]
ME=['auroc','auprc','sens','spec','ppv','f1','brier','brier_platt','spec_at_sens80']
def met(e,p,q,wt,th):
    a,b,c=wauc(e,p,wt); f=p>=th; tp=(wt*e*f).sum(); fp=(wt*(1-e)*f).sum(); P=(wt*e).sum(); N=(wt*(1-e)).sum(); return a,b,tp/P,1-fp/N,tp/(tp+fp),2*tp/(tp+fp+P),(wt*(p-e)**2).sum()/wt.sum(),(wt*(q-e)**2).sum()/wt.sum(),c
def mets(e,ps,qs,ths,wt,Z): return np.array([[met(e,p,q,w_,h) for p,q,h in zip(ps,qs,ths)] for w_ in [wt]+[wt*z for z in Z]])   # replicate x model x metric
def boot(B):
    import joblib
    from joblib import Parallel,delayed
    d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); ca,te=s['calibration'],s['test']; Q=np.load(R/'results/predictor_set_scores.npz'); TH=pd.read_csv(R/'results/algorithm_thresholds.csv',dtype={'set':str}); TH=TH[TH.tuning=='own'].set_index(['stage','set','algorithm']).threshold
    G={(t,k,a):dict(np.load(C/f'{t}_{k}_{a}.npz')) for t in T for k in SETS for a in ALG}; SP={'40':joblib.load(R/'results/staged_primary.joblib'),'21':joblib.load(R.parent/'repo21/results/staged_primary.joblib')}; dif=0
    for (t,k,a),g in G.items():    # same models as in Table S9; selected models as in Tables 2 and 3
        j=T.index(t); o=np.load(OC/f'{t}_{k}_{a}_own.npz'); x=max(np.abs(g['k'][S[te]>=j]-o['k']).max(),np.abs(g['y'][sy>=j]-o['y']).max()); dif=max(dif,x); 
        if x>1e-6: print('differs from algorithm_checks',t,k,a,x)
        if a==BM[k].model[t]: b=SP[k][t]; pr=lambda X:b['pipe'].predict_proba(X[b['sel']])[:,1]; g.update(cal=pr(XK.iloc[ca]),k=pr(XK.iloc[te]),y=pr(XY))
    print('largest difference',dif); D={'KYRBS':('k',S[te],w[te],ck[te],1),'YRBSS':('y',sy,wy,cy,2)}; rows=[]; jobs=[]
    ZZ={ds:list(DZ.replicate(v[3],B,v[4])) for ds,v in D.items()}
    for k in SETS:
        for t in T:
            j=T.index(t); rc=S[ca]>=j
            for ds,(q,st,wt,cl,seed) in D.items():
                r=st>=j; e=(st[r]>j).astype(float); ps=[];qs=[];ths=[]
                for a in ALG:
                    g=G[t,k,a]; p=g[q][r]; qs.append(platt(g['cal'][rc],(S[ca][rc]>j).astype(int),w[ca][rc])(p)); sel=a==BM[k].model[t]
                    if sel: p=Q[f'{k}|{t}|'+('KYRBS' if ds=='KYRBS' else 'YRBSS matched')]
                    ps.append(p); ths.append(float(BM[k].calibration_threshold[t]) if sel else float(TH[t,k,a]))
                jobs.append((k,t,ds,e,ps,qs,ths,wt[r],[z[r] for z in ZZ[ds]]))
    res=Parallel(n_jobs=12,batch_size=1)(delayed(mets)(*x[3:]) for x in jobs)
    ci=lambda v:(v[0],*np.percentile(v[1:],[2.5,97.5]))
    for (k,t,ds,e,ps,qs,ths,*_),o in zip(jobs,res):
        l,b=ALG.index(LR),ALG.index(BM[k].model[t])
        for i,me in enumerate(ME):
            for n,a in enumerate(ALG):
                rows.append((k,t,ds,a,'value',me,*ci(o[:,n,i])))
                if n!=l: rows.append((k,t,ds,a,'minus logistic regression',me,*ci(o[:,n,i]-o[:,l,i])))
            rows.append((k,t,ds,'selected','minus logistic regression',me,*ci(o[:,b,i]-o[:,l,i]))); tr=[n for n in range(6) if n!=l]; rows.append((k,t,ds,'mean of five ensembles','minus logistic regression',me,*ci(o[:,tr,i].mean(1)-o[:,l,i])))
    pd.DataFrame(rows,columns='set stage data algorithm quantity metric est lo hi'.split()).to_csv(R/'results/candidate_performance.csv',index=False)
    # selection rule: AUPRC in the tuning split and frequency of selection
    rows=[]
    for k in SETS:
        for t in T:
            j=T.index(t); i0=G[t,k,LR]['ti']; e=(S[i0]>j).astype(float); W=[w[i0]]+[w[i0]*z for z in DZ.replicate(ck[i0],B,3,frame='KYRBS tuning_validation')]; v=np.array([[wauc(e,G[t,k,a]['tune'],x)[1] for a in ALG] for x in W]); win=np.bincount(v[1:].argmax(1),minlength=6)/B; l=ALG.index(LR)
            for n,a in enumerate(ALG): rows.append((k,t,a,a==BM[k].model[t],SUM[k].best_tuning_validation_auprc[t,a],*ci(v[:,n]),*ci(v[:,n]-v[:,l]),win[n],len(i0),int(e.sum())))
    z=pd.DataFrame(rows,columns='set stage algorithm selected stored_auprc auprc lo hi diff_lr diff_lo diff_hi selection_frequency n events'.split()); z.to_csv(R/'results/candidate_selection.csv',index=False); print(z.round(4).to_string())
    # integrated framework: selected algorithms at every stage versus logistic regression at every stage
    rows=[]
    for k in SETS:
        P={}
        for lab in('selected','logistic'):
            for ds,(q,*_) in D.items():
                x=[]
                for j,t in enumerate(T): g=G[t,k,BM[k].model[t] if lab=='selected' else LR]; rc=S[ca]>=j; x.append(platt(g['cal'][rc],(S[ca][rc]>j).astype(int),w[ca][rc])(g[q]))
                P[lab,ds]=np.cumprod(np.stack(x,1),1)
        for ds,(q,st,wt,cl,seed) in D.items():
            for j,ep in enumerate(('ideation','plan','attempt')):
                e=(st>j).astype(float); f=lambda p,x:(*wauc(e,p,x)[:2],(x*(p-e)**2).sum()/x.sum()); o=np.array([[f(P[a,ds][:,j],x) for a in('selected','logistic')] for x in [wt]+[wt*z for z in ZZ[ds]]])
                for i,me in enumerate(('auroc','auprc','brier')): rows+=[(k,ds,ep,'selected',me,*ci(o[:,0,i])),(k,ds,ep,'logistic regression',me,*ci(o[:,1,i])),(k,ds,ep,'selected minus logistic regression',me,*ci(o[:,0,i]-o[:,1,i]))]
    z=pd.DataFrame(rows,columns='set data endpoint model metric est lo hi'.split()); z.to_csv(R/'results/candidate_integrated.csv',index=False); print(z[z.metric!='brier'].round(4).to_string())
    # SHAP for logistic regression
    from scipy.stats import spearmanr
    SI=pd.read_csv(R/'results/shap_importance.csv').set_index(['stage','predictor']); rows=[]; ck_=[]
    for j,t in enumerate(T):
        g=G[t,'40',LR]; r=te[S[te]>=j]; A=np.abs(g['sv']); W=[w[r]]+[w[r]*z for z in DZ.replicate(ck[r],B,4)]; v=np.array([(x[:,None]*A).sum(0)/x.sum() for x in W]); o=pd.DataFrame(dict(stage=t,predictor=g['names'],mean_abs_shap=v[0],lo=np.percentile(v[1:],2.5,0),hi=np.percentile(v[1:],97.5,0))); o['share']=o.mean_abs_shap/o.mean_abs_shap.sum(); o['rank']=o.mean_abs_shap.rank(ascending=False).astype(int)
        u=SI.loc[t].reindex(o.predictor); o['selected_share']=u.share.to_numpy(); o['selected_rank']=u['rank'].to_numpy(); rows.append(o.sort_values('rank')); c=o.dropna(); sd=g['sad']; q=g['sv'][:,list(g['names']).index('M_SAD')]
        ck_.append((t,len(r),len(o),len(c),spearmanr(c.mean_abs_shap,c.selected_share)[0],len(set(o[o['rank']<=10].predictor)&set(o[o.selected_rank<=10].predictor)),q[sd==1].mean(),q[sd==2].mean(),int(g['nz']),int(g['nc'])))
    pd.concat(rows).to_csv(R/'results/candidate_lr_shap.csv',index=False); z=pd.DataFrame(ck_,columns='stage n predictors common spearman top10_overlap sad_no sad_yes nonzero_coefficients coefficients'.split()); z.to_csv(R/'results/candidate_lr_shap_checks.csv',index=False); print(z.round(3).to_string()); print(pd.concat(rows).query('rank<=10').round(3).to_string())
if __name__=='__main__': fit() if sys.argv[2]=='fit' else boot(int(sys.argv[3]))
