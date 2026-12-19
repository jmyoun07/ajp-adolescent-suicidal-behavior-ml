"""Reference periods of the predictors relative to the 12 month suicide items (Reviewer 1, comment 6).
1 share of SHAP attribution by reference period. 2 models refitted with predictors restricted by reference period (same algorithm and hyperparameters, new calibration threshold).
Usage: recall_checks.py <raw data folder> <B> <predictor set: 40 or 21>"""
import joblib
from common import *
import match_yrbss as H
PK=Path(sys.argv[1]); B=int(sys.argv[2]); k=sys.argv[3]
src=(R/'refit_sets.py').read_text(encoding='utf-8'); exec(src[src.index('SETS='):src.index('MK,MY=')].replace("ver={'original':yo,'matched':H.match(yo,q,'lower'),'matched_higher':H.match(yo,q,'upper')}","ver={'matched':H.match(yo,q,'lower')}"))
exec("MK,MY=mult(ck,B),mult(cy,B)")
G={'background':'SEX AGE_M GRADE SCHOOL STYPE CTYPE CITY E_SES E_RES family_composition parental_education','12 months':'M_SAD M_LON V_TRT I_SCH_TRT E_S_RCRD','usual or current state':'M_STR PR_HT PR_BI adolescent_bmi_category',
 '7 or 30 days':'WC_MN M_SLP_EN sleep_daily_min smartphone_daily_min AC_DAYS AC_AMNT AC_DRUNK current_tobacco_type TC_AMNT secondhand_smoke_any PA_TOT vigorous_activity_days PA_MSC sedentary_daily_min F_BR F_FRUIT sweet_drink_freq F_FASTFOOD F_WAT','lifetime':'drug_use_ever'}
G={a:b.split() for a,b in G.items()}; assert sorted(sum(G.values(),[]))==sorted(PREDS)
if k=='40':
    im=pd.read_csv(R/'results/shap_importance.csv'); g={p:a for a,v in G.items() for p in v}; im['period']=im.predictor.map(g); im.groupby(['stage','period']).share.sum().unstack().to_csv(R/'results/attribution_by_period.csv'); print(im.groupby(['stage','period']).share.sum().unstack().round(3).to_string())
fd,lst=SETS[k]; I=PK/fd/'kyrbs_internal'; HP=json.load(open(I/'best_hyperparameters.json')); bm=pd.read_csv(I/'best_model_by_transition.csv').set_index('transition'); LL=PREDS if lst is None else pd.read_csv(PK/'04_metadata'/lst,encoding='utf-8-sig').iloc[:,0].tolist()
MD=joblib.load({'40':R/'results/staged_primary.joblib','21':R.parent/'repo21/results/staged_primary.joblib'}[k])     # models of the reported analyses
def refit(L):
    o={}
    for t in K.TRANSITIONS:
        mod=bm.loc[t.name].model; p=HP[f'{t.name}__{mod}']; sub=d.eval(t.subset_query).to_numpy(bool); g=np.flatnonzero(sub); Y=d.loc[sub].eval(t.positive_query).to_numpy(int); li={a:K.local_indices_from_master(g,v) for a,v in s.items()}; Xs=XK.loc[sub].reset_index(drop=True); ws=w[sub]
        sel=K.select_features_by_missingness(d.loc[sub,L].reset_index(drop=True).iloc[li['train']],L,p['missing_threshold']); tr=np.concatenate([li['train'],li['tuning_validation']]); fw=ws[tr]*K.weighted_class_factor(Y[tr],p['class_balance']); fw/=fw.mean(); pipe=K.build_pipeline(mod,p,sel); pipe.fit(Xs.iloc[tr][sel],Y[tr],model__sample_weight=fw)
        thr,_=K.optimize_threshold_balanced_accuracy(Y[li['calibration']],K.get_positive_proba(pipe,Xs.iloc[li['calibration']][sel]),ws[li['calibration']]); o[t.name[:2]]=dict(pipe=pipe,sel=sel,thr=thr)
    return o
V={'all':LL,'without 12 months':[x for x in LL if x not in G['12 months']],'7 or 30 days only':[x for x in LL if x in G['7 or 30 days']],'background only':[x for x in LL if x in G['background']]}
rows=[]; BS={}; PT={}
for lab,L in V.items():
    M={a:dict(b,thr=b['thr_stored']) for a,b in MD.items()} if lab=='all' else refit(L); print(k,lab,len(L),flush=True)
    for ds,X in (('KYRBS',XK.iloc[tst]),('YRBSS',XY['matched'].iloc[yi])):
        S,W,MM=(sk,wk,MK) if ds=='KYRBS' else (st,wy,MY)
        for j,t in enumerate(('T1','T2','T3')):
            r=S>=j; e=(S[r]>j).astype(float); p=M[t]['pipe'].predict_proba(X.loc[r][M[t]['sel']])[:,1]; PT[ds,lab,t]=met(e,p,W[r],M[t]['thr']); BS[ds,lab,t]=pd.DataFrame([met(e,p,W[r]*z[r],M[t]['thr']) for z in MM])
            for a,v in PT[ds,lab,t].items(): rows.append((k,ds,lab,len(L),t,a,v,*np.nanpercentile(BS[ds,lab,t][a],[2.5,97.5])))
            if lab!='all':
                for a in PT[ds,lab,t]: rows.append((k,ds,lab+' minus all',len(L),t,a,PT[ds,lab,t][a]-PT[ds,'all',t][a],*np.nanpercentile(BS[ds,lab,t][a]-BS[ds,'all',t][a],[2.5,97.5])))
            z=[q_ for q_ in rows if q_[1:3]==(ds,lab) and q_[4:6]==(t,'auroc')][0]; print('  ',ds,t,'AUROC %.3f (%.3f %.3f)'%z[6:],flush=True)
pd.DataFrame(rows,columns=['set','data','analysis','n_predictors','stage','metric','est','lo','hi']).to_csv(R/f'results/recall_checks_{k}.csv',index=False); print('DONE',k)
