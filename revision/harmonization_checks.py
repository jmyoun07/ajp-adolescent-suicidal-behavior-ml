"""How unavailable and proxy predictors affect external validation (Reviewer 1, comment 4).
1 masking: the 40 predictor models applied to KYRBS test data in which predictors absent from YRBSS, or not comparable, are set to missing.
2 paired differences between predictor sets. 3 the same masking in YRBSS, one proxy at a time. 4 attribution by mapping tier. 5 association of each proxy with each outcome.
Usage: harmonization_checks.py <raw data folder> <B>"""
import joblib
from common import *
import match_yrbss as H
PK=Path(sys.argv[1]); B=int(sys.argv[2])
src=(R/'refit_sets.py').read_text(encoding='utf-8'); exec(src[src.index('SETS='):src.index('MK,MY=')].replace("yo=load_yrbss(); q=H.raw(R); ver={'original':yo,'matched':H.match(yo,q,'lower'),'matched_higher':H.match(yo,q,'upper')}","yo=load_yrbss(); q=H.raw(R); ver={'matched':H.match(yo,q,'lower')}"))
exec("MK,MY=mult(ck,B),mult(cy,B)")
mp=pd.read_csv(PK/'04_metadata/yrbss2023_40predictor_mapping_table.csv',encoding='utf-8-sig').set_index('kyrbs_variable').mapping_level
UN=[p for p in PREDS if mp[p]=='Unavailable']; NE=[p for p in PREDS if mp[p] in('Low proxy','Low','Partial')]; assert len(UN)==12 and len(NE)==7
def fit(k):
    fd,lst=SETS[k]; I=PK/fd/'kyrbs_internal'; HP=json.load(open(I/'best_hyperparameters.json')); bm=pd.read_csv(I/'best_model_by_transition.csv').set_index('transition'); L=PREDS if lst is None else pd.read_csv(PK/'04_metadata'/lst,encoding='utf-8-sig').iloc[:,0].tolist(); out={}
    for t in K.TRANSITIONS:
        b=bm.loc[t.name]; mod=b.model; p=HP[f'{t.name}__{mod}']; th=float(b.test_threshold if 'test_threshold' in b else b.calibration_threshold)
        sub=d.eval(t.subset_query).to_numpy(bool); g=np.flatnonzero(sub); Y=d.loc[sub].eval(t.positive_query).to_numpy(int); li={a:K.local_indices_from_master(g,v) for a,v in s.items()}; Xs=XK.loc[sub].reset_index(drop=True); ws=w[sub]
        sel=K.select_features_by_missingness(d.loc[sub,L].reset_index(drop=True).iloc[li['train']],L,p['missing_threshold']); tr=np.concatenate([li['train'],li['tuning_validation']]); fw=ws[tr]*K.weighted_class_factor(Y[tr],p['class_balance']); fw/=fw.mean()
        pipe=K.build_pipeline(mod,p,sel); pipe.fit(Xs.iloc[tr][sel],Y[tr],model__sample_weight=fw)
        thr,_=K.optimize_threshold_balanced_accuracy(Y[li['calibration']],K.get_positive_proba(pipe,Xs.iloc[li['calibration']][sel]),ws[li['calibration']])
        out[t.name[:2]]=dict(pipe=pipe,sel=sel,thr=thr,thr_stored=th,model=mod); print(k,t.name[:2],mod,'thr',round(thr,4),'stored',round(th,4),flush=True)
    return out
M={'40':joblib.load(R/'results/staged_primary.joblib')}
for k in('28','21'): M[k]=fit(k)
joblib.dump(M['21'],R.parent/'repo21/results/staged_primary.joblib'); joblib.dump(M['28'],R/'results/staged_28.joblib')
def blank(X,v):
    X=X.copy()
    for c_ in v: X[c_]=np.nan if c_ in K.CONTINUOUS_VARS else '__MISSING__'
    return X
XA=XK.iloc[tst]; XB=XY['matched'].iloc[yi]
# encoder knowledge of a missing category
for t in('T1','T2','T3'):
    pre=M['40'][t]['pipe'].named_steps['preprocess']; oh=pre.named_transformers_['cat'].named_steps['onehot']; cols=[x for n,_,x in pre.transformers_ if n=='cat'][0]; print(t,'unavailable predictors whose missing category was seen in training:',[c_ for c_,v in zip(cols,oh.categories_) if c_ in UN and '__MISSING__' in list(v)],flush=True)
V=[('KYRBS','all','40',XA,[]),('KYRBS','without 12 unavailable','40',XA,UN),('KYRBS','without 12 unavailable and 7 noncomparable','40',XA,UN+NE),('KYRBS','set 28','28',XA,[]),('KYRBS','set 21','21',XA,[]),
   ('YRBSS','all','40',XB,[]),('YRBSS','without 7 noncomparable','40',XB,NE),('YRBSS','without V_TRT','40',XB,['V_TRT']),('YRBSS','without M_LON','40',XB,['M_LON']),('YRBSS','without V_TRT and M_LON','40',XB,['V_TRT','M_LON']),('YRBSS','set 28','28',XB,[]),('YRBSS','set 21','21',XB,[]),
   ('YRBSS','set 28 without 7 noncomparable','28',XB,NE)]
rows=[]; BS={}; PT={}; PR={}
for ds,lab,k,X,bl in V:
    S,W,MM=(sk,wk,MK) if ds=='KYRBS' else (st,wy,MY); Xb=blank(X,bl)
    for j,t in enumerate(('T1','T2','T3')):
        r=S>=j; e=(S[r]>j).astype(float); m_=M[k][t]; p=m_['pipe'].predict_proba(Xb.loc[r][m_['sel']])[:,1]; th=m_['thr_stored']; PT[ds,lab,t]=met(e,p,W[r],th); PR[ds,lab,t]=p; BS[ds,lab,t]=pd.DataFrame([met(e,p,W[r]*z[r],th) for z in MM])
        for a,v in PT[ds,lab,t].items(): rows.append((ds,lab,t,a,v,*np.nanpercentile(BS[ds,lab,t][a],[2.5,97.5])))
    print(ds,lab,' | '.join(f"{t} {PT[ds,lab,t]['auroc']:.3f} se {PT[ds,lab,t]['sens']:.3f} sp {PT[ds,lab,t]['spec']:.3f} oe {PT[ds,lab,t]['oe']:.2f}" for t in('T1','T2','T3')),flush=True)
for ds,a_,b_ in [('KYRBS','without 12 unavailable','all'),('KYRBS','without 12 unavailable and 7 noncomparable','all'),('KYRBS','set 28','all'),('KYRBS','set 21','all'),('KYRBS','without 12 unavailable','set 28'),('YRBSS','set 28','all'),('YRBSS','set 21','all'),('YRBSS','set 21','set 28'),('YRBSS','without 7 noncomparable','all'),('YRBSS','without V_TRT','all'),('YRBSS','without M_LON','all'),('YRBSS','without V_TRT and M_LON','all')]:
    for t in('T1','T2','T3'):
        for a in PT[ds,a_,t]:
            dl=BS[ds,a_,t][a]-BS[ds,b_,t][a]; rows.append((ds,f'{a_} minus {b_}',t,a,PT[ds,a_,t][a]-PT[ds,b_,t][a],*np.nanpercentile(dl,[2.5,97.5])))
        x=rows[-10:]; x=[z for z in rows[-len(PT[ds,a_,t]):] if z[3] in('auroc','spec','sens')]; print(ds,a_,'minus',b_,t,' '.join(f'{z[3]} {z[4]:+.3f} ({z[5]:+.3f} {z[6]:+.3f})' for z in x),flush=True)
pd.DataFrame(rows,columns=['data','analysis','stage','metric','est','lo','hi']).to_csv(R/'results/harmonization_checks.csv',index=False)
# attribution by tier
im=pd.read_csv(R/'results/shap_importance.csv'); im['tier']=im.predictor.map(lambda x:'unavailable' if x in UN else 'noncomparable' if x in NE else 'comparable'); sh=im.groupby(['stage','tier']).share.sum().unstack(); sh.to_csv(R/'results/attribution_by_tier.csv'); print(sh.round(3)); print(im[im.tier!='comparable'].sort_values(['stage','rank'])[['stage','predictor','tier','rank','share']].groupby('stage').head(6))
# association of shared items with the outcomes in each survey: AUROC like ranking by the KYRBS observed event rate per category is avoided; odds ratios of a prespecified high category are used
HI=dict(V_TRT=lambda x:x>=2,M_LON=lambda x:x>=4,M_SLP_EN=lambda x:x>=4,E_RES=lambda x:x>=2,M_SAD=lambda x:x==2,drug_use_ever=lambda x:x==2,current_tobacco_type=lambda x:x>=1,AC_DAYS=lambda x:(x>=2)&(x<9000),WC_MN=lambda x:x==2,E_S_RCRD=lambda x:x>=4,SEX=lambda x:x==2,smartphone_daily_min=lambda x:x>=120,vigorous_activity_days=lambda x:x>=4,PA_TOT=lambda x:x>=4)
A=[]
KD=d.iloc[np.flatnonzero(m)].reset_index(drop=True); kw=K.normalized_weight(KD.W); kst=KD.sui_stage_highest.to_numpy(); kcl=(KD.YEAR.astype(int).astype(str)+'_'+KD.CLUSTER.astype(str)).to_numpy(); YD=ver['matched'].iloc[yi].reset_index(drop=True)
for ds,DF,S,W,cl in(('KYRBS',KD,kst,kw,kcl),('YRBSS',YD,st,wy,cy)):
    mu=mult(cl,B)
    for v,f in HI.items():
        x=pd.to_numeric(DF[v],errors='coerce').to_numpy(float); ok=~np.isnan(x); h=f(x)
        for j,t in enumerate(('T1','T2','T3')):
            z=ok&(S>=j); e=(S>j)[z]; hh=h[z]
            def lor(wt): a=(wt*(hh&e)).sum(); b=(wt*(hh&~e)).sum(); c_=(wt*(~hh&e)).sum(); d_=(wt*(~hh&~e)).sum(); return np.log(a*d_/(b*c_))
            o=lor(W[z]); bs=[lor(W[z]*mm[z]) for mm in mu]; bs=[q_ for q_ in bs if np.isfinite(q_)]; lo,hi=np.exp(np.percentile(bs,[2.5,97.5])); A.append((ds,v,t,float((W[z]*hh).sum()/W[z].sum()),np.exp(o),lo,hi))
A=pd.DataFrame(A,columns=['data','predictor','stage','prevalence','or','lo','hi']); A.to_csv(R/'results/proxy_associations.csv',index=False)
print(A.assign(t=lambda q_:q_.apply(lambda z:f'{100*z.prevalence:.1f}% OR {z["or"]:.2f} ({z.lo:.2f} {z.hi:.2f})',axis=1)).pivot(index=['predictor','stage'],columns='data',values='t').to_string())
np.savez_compressed(R/'results/masked_scores.npz',**{'|'.join(k):v for k,v in PR.items()})
