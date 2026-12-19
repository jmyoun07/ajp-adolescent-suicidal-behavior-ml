"""Additional checks for Reviewer 1, comment 15 (run candidate_checks.py first).
Usage: candidate_extra_checks.py <raw data folder> mask       selected models and logistic regression with the 12 unavailable predictors set to missing in KYRBS
       candidate_extra_checks.py <raw data folder> threads    tuning AUPRC of XGBoost and CatBoost by number of processor threads"""
import sys; MODE=sys.argv.pop()
src0=open('candidate_checks.py',encoding='utf-8').read(); exec(src0[:src0.index("if __name__==")].replace('Path(__file__)','Path("candidate_checks.py").resolve()'))
d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); dev=np.concatenate([s['train'],s['tuning_validation']])
if MODE=='mask':
    import joblib
    SP=joblib.load(R/'results/staged_primary.joblib'); y=H.match(load_yrbss(),H.raw(R),'lower'); un=[c for c in PREDS if y[c].isna().all()]; print(len(un),un); assert len(un)==12
    te=s['test']; dm=d[PREDS].iloc[te].copy(); dm[un]=np.nan; XM=K.clean_x_for_model(dm); XF=XK.iloc[te]; Z=list(DZ.replicate(ck[te],int(1000),1)); rows=[]
    for j,t in enumerate(T):
        p=HP['40'][f'{NM[t]}__{LR}']; ix=lambda v:v[S[v]>=j]; Y=(S>j).astype(int); sel=K.select_features_by_missingness(d.loc[ix(s['train']),PREDS].reset_index(drop=True),PREDS,p['missing_threshold']); tr=ix(dev); fw=w[tr]*K.weighted_class_factor(Y[tr],p['class_balance']); fw/=fw.mean(); q=make(LR,p,sel); q.fit(XK.iloc[tr][sel],Y[tr],model__sample_weight=fw)
        r=S[te]>=j; e=(S[te][r]>j).astype(float); b=SP[t]; P=np.stack([b['pipe'].predict_proba(x.loc[r][b['sel']])[:,1] for x in(XF,XM)]+[q.predict_proba(x.loc[r][sel])[:,1] for x in(XF,XM)]); wt=w[te][r]
        v=np.array([[wauc(e,a,x)[:2] for a in P] for x in [wt]+[wt*z[r] for z in Z]])
        for i,me in enumerate(('auroc','auprc')):
            V=v[:,:,i]; U=dict(selected_full=V[:,0],selected_masked=V[:,1],logistic_full=V[:,2],logistic_masked=V[:,3],difference_full=V[:,0]-V[:,2],difference_masked=V[:,1]-V[:,3])
            for n,x in U.items(): rows.append((t,me,n,x[0],*np.percentile(x[1:],[2.5,97.5])))
    o=pd.DataFrame(rows,columns='stage metric quantity est lo hi'.split()); o.to_csv(R/'results/candidate_masking.csv',index=False); print(o.round(4).to_string())
else:
    out=[]
    for a in('xgboost','catboost'):
        for k in SETS:
            for j,t in enumerate(T):
                p=HP[k][f'{NM[t]}__{a}']; Y=(S>j).astype(int); tr0=s['train']; sel=K.select_features_by_missingness(d.loc[tr0[S[tr0]>=j],LL[k]].reset_index(drop=True),LL[k],p['missing_threshold']); a1,a2=tune_ix(S,m,s,j); fw=w[a1]*K.weighted_class_factor(Y[a1],p['class_balance']); fw/=fw.mean()
                for n in(1,2,3,4,6,8,10,12):
                    q=K.build_pipeline(a,p,sel); q.steps[-1][1].set_params(**{'thread_count' if a=='catboost' else 'n_jobs':n}); q.fit(XK.iloc[a1][sel],Y[a1],model__sample_weight=fw); out.append((a,k,t,round(SUM[k].best_tuning_validation_auprc[t,a],5),n,round(wauc(Y[a2].astype(float),q.predict_proba(XK.iloc[a2][sel])[:,1],w[a2])[1],5)))
    pd.DataFrame(out,columns='algorithm set stage stored_auprc threads auprc'.split()).to_csv(R/'results/candidate_threads.csv',index=False)
