"""Verification of the alcohol recoding and its effect on performance (Reviewer 1, comment 5).
1 skip rule in the raw KYRBS files and in YRBSS before and after correction. 2 paired effect of the correction with every other item matched.
3 other ways to handle incomplete alcohol responses. 4 models refitted without the three alcohol predictors.
Usage: alcohol_checks.py <raw data folder> <B> <folder with the raw KYRBS .sav files> <predictor set: 40, 28, 21, or verify>"""
import joblib
from common import *
import match_yrbss as H
PK=Path(sys.argv[1]); B=int(sys.argv[2]); KZ=Path(sys.argv[3]); k=sys.argv[4]
src=(R/'refit_sets.py').read_text(encoding='utf-8'); exec(src[src.index('SETS='):src.index('MK,MY=')].replace("ver={'original':yo,'matched':H.match(yo,q,'lower'),'matched_higher':H.match(yo,q,'upper')}","ver={'matched':H.match(yo,q,'lower')}"))
AL=['AC_DAYS','AC_DRUNK','AC_AMNT']; M=ver['matched']; oth=[g for g in H.GROUPS if not g.startswith('alcohol')]
never,cur,none=q.Q41.eq(1),q.Q42.between(2,7),q.Q41.eq(1)|q.Q42.eq(1)
def variant(n):
    if n=='before correction': return H.match(yo,q,'lower',oth)
    if n=='skip code only': return H.match(yo,q,'lower',oth+['alcohol_skip'])
    y=M.copy()
    if n=='undetermined set to missing': y.loc[q.Q41.isna()&q.Q42.eq(1),'AC_DAYS']=np.nan; y.loc[q.Q42.isna()&~never,['AC_DRUNK','AC_AMNT']]=np.nan
    if n=='lowest option for missing': y.loc[cur&y.AC_DRUNK.isna(),'AC_DRUNK']=1.; y.loc[cur&y.AC_AMNT.isna(),'AC_AMNT']=1.
    if n=='highest option for missing': y.loc[cur&y.AC_DRUNK.isna(),'AC_DRUNK']=4.; y.loc[cur&y.AC_AMNT.isna(),'AC_AMNT']=5.
    return y
if k=='verify':
    import pyreadstat
    out=[]
    for yr in range(2020,2025):
        z,_=pyreadstat.read_sav(str(next(KZ.rglob(f'kyrbs{yr}.sav')))); z.columns=[x.upper() for x in z.columns]; n=lambda v:pd.to_numeric(z[v],errors='coerce')
        sk=n('AC_DAYS').isin([1,9999]); ts=n('TC_DAYS').isin([1,9999]); out.append((yr,len(z),int(n('AC_LT').eq(1).sum()),int((n('AC_LT').eq(1)!=n('AC_DAYS').eq(9999)).sum()),int(sk.sum()),int((sk!=n('AC_DRUNK').eq(9999)).sum()),int((sk!=n('AC_AMNT').eq(9999)).sum()),int(z[AL].isna().sum().sum()),int((ts!=n('TC_AMNT').eq(9999)).sum())))
    V=pd.DataFrame(out,columns=['year','n','never_drinkers','days_code_mismatch','no_drinking_30d','drunk_code_mismatch','amount_code_mismatch','missing','tobacco_amount_mismatch']); V.to_csv(R/'results/alcohol_rule_kyrbs.csv',index=False); print(V.to_string())
    D=d[m]; kw=K.normalized_weight(D.W); rows=[]
    Y=lambda X:X.iloc[yi].reset_index(drop=True); qq=q.iloc[yi].reset_index(drop=True); nv=qq.Q41.eq(1); no=nv|qq.Q42.eq(1)
    for lab,X,W in(('KYRBS',D.reset_index(drop=True),kw),('YRBSS before',Y(yo),wy),('YRBSS after',Y(M),wy)):
        S=D.sui_stage_highest.to_numpy() if lab=='KYRBS' else st
        for v in AL:
            x=pd.to_numeric(X[v]); f=x.eq(9999).to_numpy(); ok=x.notna().to_numpy(); should=(nv if v=='AC_DAYS' else no).to_numpy() if lab!='KYRBS' else f
            rows.append((lab,v,int(f.sum()),100*(W*f).sum()/W[ok].sum(),100*(W*f).sum()/W.sum(),100*(W*~ok).sum()/W.sum(),int((~ok).sum()),int(should.sum()),int((should&f).sum())))
        x=pd.to_numeric(X.AC_DAYS); ok=x.notna().to_numpy()
        for g,f in(('never',x.eq(9999)),('past',x.eq(1)),('current',x.between(2,7))):
            f=f.to_numpy(); rows.append((lab,'status '+g,int(f.sum()),100*(W*f).sum()/W[ok].sum(),100*(W*f*(S>0)).sum()/(W*f).sum(),*[np.nan]*4))
    T=pd.DataFrame(rows,columns=['data','item','n_skip','pct_valid','pct_all_or_ideation','missing_pct','missing_n','should_have_code','correctly_coded']); T.to_csv(R/'results/alcohol_skip_codes.csv',index=False); print(T.round(2).to_string())
    mt=Y(M); print('current drinkers',int(qq.Q42.between(2,7).sum()),'missing amount',int((qq.Q42.between(2,7)&mt.AC_AMNT.isna()).sum()),'missing drunk',int((qq.Q42.between(2,7)&mt.AC_DRUNK.isna()).sum()),'Q41 missing Q42=1',int((qq.Q41.isna()&qq.Q42.eq(1)).sum()),'Q42 missing coded drunk',int((qq.Q42.isna()&~nv&mt.AC_DRUNK.notna()).sum()),'amount',int((qq.Q42.isna()&~nv&mt.AC_AMNT.notna()).sum()))
    z=mt.AC_DAYS.notna(); print('codes agree when days observed',((mt.AC_DAYS.isin([1,9999])==mt.AC_DRUNK.eq(9999))[z]).mean(),((mt.AC_DAYS.isin([1,9999])==mt.AC_AMNT.eq(9999))[z]).mean())
    a=yo.W.to_numpy(float); v=q.Q42.notna().to_numpy(); print('full file current use %.2f'%(100*(a*q.Q42.between(2,7)).sum()/a[v].sum()),'binge %.2f'%(100*(a*(q.Q43>1)).sum()/a[q.Q43.notna()].sum()),'n',len(q)); sys.exit()
exec("MK,MY=mult(ck,B),mult(cy,B)")
MD=joblib.load({'40':R/'results/staged_primary.joblib','28':R/'results/staged_28.joblib','21':R.parent/'repo21/results/staged_primary.joblib'}[k])
def refit():
    fd,lst=SETS[k]; I=PK/fd/'kyrbs_internal'; HP=json.load(open(I/'best_hyperparameters.json')); bm=pd.read_csv(I/'best_model_by_transition.csv').set_index('transition'); L=PREDS if lst is None else pd.read_csv(PK/'04_metadata'/lst,encoding='utf-8-sig').iloc[:,0].tolist(); L=[x for x in L if x not in AL]; o={}
    for t in K.TRANSITIONS:
        mod=bm.loc[t.name].model; p=HP[f'{t.name}__{mod}']; sub=d.eval(t.subset_query).to_numpy(bool); g=np.flatnonzero(sub); Y=d.loc[sub].eval(t.positive_query).to_numpy(int); li={a:K.local_indices_from_master(g,v) for a,v in s.items()}; Xs=XK.loc[sub].reset_index(drop=True); ws=w[sub]
        sel=K.select_features_by_missingness(d.loc[sub,L].reset_index(drop=True).iloc[li['train']],L,p['missing_threshold']); tr=np.concatenate([li['train'],li['tuning_validation']]); fw=ws[tr]*K.weighted_class_factor(Y[tr],p['class_balance']); fw/=fw.mean(); pipe=K.build_pipeline(mod,p,sel); pipe.fit(Xs.iloc[tr][sel],Y[tr],model__sample_weight=fw)
        thr,_=K.optimize_threshold_balanced_accuracy(Y[li['calibration']],K.get_positive_proba(pipe,Xs.iloc[li['calibration']][sel]),ws[li['calibration']]); o[t.name[:2]]=dict(pipe=pipe,sel=sel,thr_stored=thr)
    return o
NA=refit(); C=lambda y:K.clean_x_for_model(y[PREDS]).iloc[yi]; full=(M[AL].notna().all(axis=1)).to_numpy()[yi]
V=[('KYRBS','corrected',MD,XK.iloc[tst]),('KYRBS','without alcohol',NA,XK.iloc[tst]),('YRBSS','corrected',MD,C(M))]+[('YRBSS',n,MD,C(variant(n))) for n in('before correction','skip code only','undetermined set to missing','lowest option for missing','highest option for missing')]+[('YRBSS','without alcohol',NA,C(M)),('YRBSS','complete alcohol data',MD,C(M))]
rows=[]; BS={}; PT={}
for ds,lab,MM_,X in V:
    S,W,MM=(sk,wk,MK) if ds=='KYRBS' else (st,wy,MY)
    for j,t in enumerate(('T1','T2','T3')):
        r=S>=j
        if lab=='complete alcohol data': r=r&full
        e=(S[r]>j).astype(float); mo=MM_[t]; p=mo['pipe'].predict_proba(X.loc[r][mo['sel']])[:,1]; th=mo['thr_stored']; PT[ds,lab,t]=met(e,p,W[r],th); BS[ds,lab,t]=pd.DataFrame([met(e,p,W[r]*z[r],th) for z in MM])
        for a,v in PT[ds,lab,t].items(): rows.append((k,ds,lab,t,a,v,*np.nanpercentile(BS[ds,lab,t][a],[2.5,97.5]),int(r.sum())))
        if lab!='corrected':
            for a in PT[ds,lab,t]: rows.append((k,ds,lab+' minus corrected',t,a,PT[ds,lab,t][a]-PT[ds,'corrected',t][a],*np.nanpercentile(BS[ds,lab,t][a]-BS[ds,'corrected',t][a],[2.5,97.5]),int(r.sum())))
            g=lambda a:'%.3f (%+.3f %+.3f %+.3f)'%((PT[ds,lab,t][a],)+rows[-10+list(PT[ds,lab,t]).index(a)][5:8])
        else: g=lambda a:'%.3f'%PT[ds,lab,t][a]
        print(k,ds,lab,t,int(r.sum()),' '.join(a+' '+g(a) for a in('auroc','auprc','sens','spec','flag')),flush=True)
pd.DataFrame(rows,columns=['set','data','analysis','stage','metric','est','lo','hi','n']).to_csv(R/f'results/alcohol_checks_{k}.csv',index=False); print('DONE',k)
