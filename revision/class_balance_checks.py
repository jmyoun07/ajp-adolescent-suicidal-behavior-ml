"""Class imbalance handling, probability calibration, partition counts, and selected hyperparameters (Reviewer 1, comment 12).
Each selected model is refitted with the three options of the search space (none, sqrt_balanced, balanced), all other hyperparameters unchanged.
Calibration: O/E ratio, intercept (logit of the prediction as offset), slope, Brier score; before and after logistic (Platt) recalibration in the KYRBS
calibration split. Thresholds maximize balanced accuracy in the calibration split. Paired cluster bootstrap.
Usage: class_balance_checks.py <raw data folder> <B>; refit_sets.py must be run first"""
from common import *
import design as DZ
import match_yrbss as H
from joblib import Parallel,delayed
PK=Path(sys.argv[1]); B=int(sys.argv[2]); T=['T1','T2','T3']; MO=['none','sqrt_balanced','balanced']
src=(R/'algorithm_checks.py').read_text(encoding='utf-8'); exec(src[src.index('SETS='):src.index('ALG=')]); exec(src[src.index('def wauc'):src.index('def met(')])
def irls(Z,y,w,off=0.,it=25):
    b=np.zeros(Z.shape[1])
    for _ in range(it):
        p=1/(1+np.exp(-np.clip(Z@b+off,-30,30))); g=Z.T@(w*(y-p)); h=(Z*(w*p*(1-p))[:,None]).T@Z; s=np.linalg.solve(h,g); b+=s
        if np.abs(s).max()<1e-8: break
    return b
lg=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))); ex=lambda x:1/(1+np.exp(-x))
ME=['auroc','auprc','sens','spec','oe','intercept','slope','brier','oe_platt','intercept_platt','slope_platt','brier_platt']
def met(e,p,q,wt,th):
    a,b,_=wauc(e,p,wt); f=p>=th; o=[a,b,(wt*e*f).sum()/(wt*e).sum(),(wt*(1-e)*~f).sum()/(wt*(1-e)).sum()]; one=np.ones((len(e),1))
    for v in(p,q): l=lg(v); o+=[(wt*e).sum()/(wt*v).sum(),irls(one,e,wt,l)[0],irls(np.c_[one,l],e,wt)[1],(wt*(v-e)**2).sum()/wt.sum()]
    return o
def cell(k,t,c,ds,seed):
    W=[c['w']]+[c['w']*x_ for x_ in DZ.replicate(c['cl'],B,seed)]
    return k,t,ds,{m:np.array([met(c['e'],c[m][0],c[m][1],w,c[m][2]) for w in W]) for m in MO}
if __name__=='__main__':
    import optuna,sklearn,xgboost,lightgbm,catboost
    d,w,m,s=load_kyrbs(); y=H.match(load_yrbss(),H.raw(R),'lower'); XK,XY=(K.clean_x_for_model(x[PREDS]) for x in(d,y)); S=d.sui_stage_highest.to_numpy(); inc=np.flatnonzero((y.sui_pattern_inconsistent==0).to_numpy()); sy=y.sui_stage_highest.fillna(-1).astype(int).to_numpy()[inc]; wy=K.normalized_weight(y.W)[inc]; cy=DZ.ylab(y)[inc]; ck=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy(str)
    rows=[]
    for j,t in enumerate(T):
        for n,ix in [(a,s[a]) for a in('train','tuning_validation','calibration','test')]+[('all',np.concatenate(list(s.values())))]: r=ix[S[ix]>=j]; e=S[r]>j; rows.append((t,n,len(r),int(e.sum()),100*e.mean(),100*np.average(e,weights=w[r]),len(set(ck[r]))))
        r=sy>=j; e=sy[r]>j; rows.append((t,'YRBSS',int(r.sum()),int(e.sum()),100*e.mean(),100*np.average(e,weights=wy[r]),len(set(cy[r]))))
    c=pd.DataFrame(rows,columns='stage partition n events pct pct_weighted clusters'.split()); c.to_csv(R/'results/partition_events.csv',index=False); print(c.round(1).to_string())
    NM={t.name[:2]:t.name for t in K.TRANSITIONS}; sel_=[]; opt=[]; jobs=[]; Q=np.load(R/'results/predictor_set_scores.npz'); dev=np.concatenate([s['train'],s['tuning_validation']])
    for k,(fd,lst) in SETS.items():
        I=PK/fd/'kyrbs_internal'; HP=json.load(open(I/'best_hyperparameters.json')); bm=pd.read_csv(I/'best_model_by_transition.csv').assign(t=lambda x:x.transition.str[:2]).set_index('t'); L=PREDS if lst is None else pd.read_csv(PK/'04_metadata'/lst,encoding='utf-8-sig').iloc[:,0].tolist(); ps=pd.read_csv(I/'model_performance_summary.csv')
        for j,t in enumerate(T):
            if k=='38' and j: continue
            for a in ps[ps.transition==NM[t]].itertuples(): opt.append((k,t,a.model,HP[f'{NM[t]}__{a.model}']['class_balance'],a.best_validation_auprc,a.model==bm.model[t]))
            mod=bm.model[t]; p0=HP[f'{NM[t]}__{mod}']; sel_+=[(k,t,mod,a,str(v)) for a,v in p0.items()]+[(k,t,mod,'threshold',str(round(float(bm.calibration_threshold[t]),4)))]
            ix=lambda v:v[S[v]>=j]; tr,ca,te=ix(dev),ix(s['calibration']),ix(s['test']); ry=inc[sy>=j]; Y=(S>j).astype(int); A=dict(KYRBS=dict(e=Y[te].astype(float),w=w[te],cl=ck[te]),YRBSS=dict(e=(sy[sy>=j]>j).astype(float),w=wy[sy>=j],cl=cy[sy>=j]))
            n1=Y[tr].mean(); sel_+=[(k,t,mod,'event to nonevent weight ratio',f'{dict(none=1.,sqrt_balanced=np.sqrt((1-n1)/n1),balanced=(1-n1)/n1)[p0["class_balance"]]:.2f}')]
            for b in MO:
                p={**p0,'class_balance':b}; se=K.select_features_by_missingness(d.loc[ix(s['train']),L].reset_index(drop=True),L,p['missing_threshold']); fw=w[tr]*K.weighted_class_factor(Y[tr],b); fw/=fw.mean(); pipe=K.build_pipeline(mod,p,se); pipe.fit(XK.iloc[tr][se],Y[tr],model__sample_weight=fw)
                pr=lambda X:pipe.predict_proba(X[se])[:,1]; pc=pr(XK.iloc[ca]); th=K.optimize_threshold_balanced_accuracy(Y[ca],pc,w[ca])[0]; pl=irls(np.c_[np.ones(len(ca)),lg(pc)],Y[ca].astype(float),w[ca]); z=dict(KYRBS=pr(XK.iloc[te]),YRBSS=pr(XY.iloc[ry]))
                if b==p0['class_balance']: th=float(bm.calibration_threshold[t]); print(k,t,mod,b,'max difference from stored scores',[float(np.abs(z[x]-Q[f'{k}|{t}|{x}'+(' matched' if x=='YRBSS' else '')]).max()) for x in z],flush=True)
                for x in z: A[x][b]=(z[x],ex(pl[0]+pl[1]*lg(z[x])),th)
            jobs+=[(k,t,A[x],x,i) for i,x in enumerate(A)]
    v=lambda m_:m_.__version__; sel_+=[('all','all','software',a,b) for a,b in dict(python=sys.version.split()[0],optuna=v(optuna),scikit_learn=v(sklearn),xgboost=v(xgboost),lightgbm=v(lightgbm),catboost=v(catboost)).items()]
    pd.DataFrame(sel_,columns='set stage algorithm parameter value'.split()).to_csv(R/'results/selected_hyperparameters.csv',index=False); pd.DataFrame(opt,columns='set stage algorithm class_balance tuning_auprc selected'.split()).to_csv(R/'results/class_balance_selected.csv',index=False)
    BS={(a[0],a[1]):a[4] for a in sel_ if a[3]=='class_balance'}; out=[]
    for k,t,ds,o in Parallel(n_jobs=14,batch_size=1)(delayed(cell)(*a) for a in jobs):
        for b in MO:
            for ref,x in(('value',o[b]),('minus none',o[b]-o['none'])):
                for i,me in enumerate(ME): out.append((k,t,ds,b,BS[k,t]==b,ref,me,x[0,i],*np.percentile(x[1:,i],[2.5,97.5])))
    o=pd.DataFrame(out,columns='set stage data class_balance selected kind metric est lo hi'.split()); o.to_csv(R/'results/class_balance_effects.csv',index=False)
    u=o[o.kind=='value'].assign(v=lambda x:x.est.map('{:.3f}'.format)+x.selected.map({True:'*',False:''})); print(u.pivot(index=['set','stage','data','class_balance'],columns='metric',values='v')[ME].to_string())
    u=o[(o.kind=='minus none')&o.metric.isin(['auroc','auprc','spec'])&(o.class_balance!='none')].assign(v=lambda x:x.est.map('{:.3f}'.format)+' ('+x.lo.map('{:.3f}'.format)+','+x.hi.map('{:.3f}'.format)+')'); print(u.pivot(index=['set','stage','data','class_balance'],columns='metric',values='v').to_string())
