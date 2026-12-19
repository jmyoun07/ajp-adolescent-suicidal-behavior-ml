"""Can performance differences between T1, T2, and T3 be attributed to the stage (Reviewer 1, comment 7).
reported        models of the article (or the common algorithm) in the observed risk sets
size            T1 and T2 refitted on random samples with the number of adolescents and events available to T3
mix planners    T1 and T2 evaluated after weighting the risk set to the predictor distribution of planners
mix ideators    T1 evaluated after weighting to the predictor distribution of ideators
size and mix    training samples of the T3 size drawn with the planner weights, evaluation with the planner weights
nested          one attempt classifier for the full population, evaluated in all adolescents, ideators, and planners
Every analysis gives AUROC and AUPRC, and AUPRC standardized to the KYRBS T3 prevalence.
Usage: stage_checks.py <raw data folder> <40|21> <own|logistic_regression|xgboost> <number of training samples>"""
import joblib,time
from common import *
import match_yrbss as H
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
PK=Path(sys.argv[1]); k=sys.argv[2]; alg=sys.argv[3]; NS=int(sys.argv[4]); B=1000; B//=1
src=(R/'refit_sets.py').read_text(encoding='utf-8'); exec(src[src.index('SETS='):src.index('MK,MY=')].replace("ver={'original':yo,'matched':H.match(yo,q,'lower'),'matched_higher':H.match(yo,q,'upper')}","ver={'matched':H.match(yo,q,'lower')}"))
fd,lst=SETS[k]; I=PK/fd/'kyrbs_internal'; HP=json.load(open(I/'best_hyperparameters.json')); bm=pd.read_csv(I/'best_model_by_transition.csv').set_index('transition'); LL=PREDS if lst is None else pd.read_csv(PK/'04_metadata'/lst,encoding='utf-8-sig').iloc[:,0].tolist()
MD=joblib.load({'40':R/'results/staged_primary.joblib','21':R.parent/'repo21/results/staged_primary.joblib'}[k])
dev=np.concatenate([s['train'],s['tuning_validation']]); S=d.sui_stage_highest.to_numpy(); rng=np.random.default_rng(20261218); cl=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy()
TR={t.name[:2]:t.name for t in K.TRANSITIONS}; J={'T1':0,'T2':1,'T3':2}
XA={'KYRBS':XK.iloc[tst].reset_index(drop=True)}; SA={'KYRBS':sk}; WA={'KYRBS':wk}; CA={'KYRBS':ck}
if k=='21': XA['YRBSS']=XY['matched'].iloc[yi].reset_index(drop=True); SA['YRBSS']=st; WA['YRBSS']=wy; CA['YRBSS']=cy
ML={a:mult(CA[a],B) for a in XA}
def spec(t):
    if alg=='own': return bm.loc[TR[t]].model,HP[f'{TR[t]}__{bm.loc[TR[t]].model}']
    if alg=='xgboost': return alg,HP[f'{TR["T3"]}__xgboost']        # one configuration for every stage
    return alg,HP[f'{TR[t]}__{alg}']
def setjobs(pipe,n=2):
    m=pipe.steps[-1][1]; m.set_params(**{'thread_count' if 'CatBoost' in type(m).__name__ else 'n_jobs':n}) if 'Logistic' not in type(m).__name__ else None
    return pipe
def fit(t,idx,y=None):
    mod,p=spec(t); Y=(S[idx]>J[t]).astype(int) if y is None else y
    sel=K.select_features_by_missingness(d.loc[idx,LL].reset_index(drop=True),LL,p['missing_threshold']); ws=w[idx]; fw=ws*K.weighted_class_factor(Y,p['class_balance']); fw=fw/fw.mean(); pipe=setjobs(K.build_pipeline(mod,p,sel)); pipe.fit(XK.iloc[idx][sel].reset_index(drop=True),Y,model__sample_weight=fw); return pipe,sel
def prob(m,X): return m[0].predict_proba(X[m[1]])[:,1]
# ---- propensity of belonging to a later risk set, cross fitted by school cluster
def enc(X): return X[LL].apply(lambda c:c if pd.api.types.is_numeric_dtype(c) else c.astype('category').cat.codes).astype(float)
def prop(X,tar,wt,grp):
    Z=enc(X).to_numpy(); o=np.zeros(len(Z))
    for a,b in GroupKFold(5).split(Z,tar,grp): o[b]=lgb.LGBMClassifier(n_estimators=150,learning_rate=.05,num_leaves=15,min_child_samples=50,subsample=.8,subsample_freq=1,colsample_bytree=.8,random_state=1,n_jobs=2,verbose=-1).fit(Z[a],tar[a],sample_weight=wt[a]).predict_proba(Z[b])[:,1]
    return o
PW={}; bal=[]
for ds in XA:
    for src_,tgt in((0,1),(0,2),(1,2)):
        r=SA[ds]>=src_; PW[ds,src_,tgt]=prop(XA[ds].loc[r],(SA[ds][r]>=tgt).astype(int),WA[ds][r],CA[ds][r] if ds=='KYRBS' else np.array([int(x.split('_')[1]) for x in CA[ds][r]])); g=PW[ds,src_,tgt]*WA[ds][r]
        if alg=='own':
            for v,f in(('M_SAD',lambda x:x==2),('M_STR',lambda x:x<=2),('M_LON',lambda x:x>=4),('SEX',lambda x:x==2),('drug_use_ever',lambda x:x==2),('AC_DAYS',lambda x:(x>=2)&(x<=7))):
                if v not in LL: continue
                x=pd.to_numeric(XA[ds].loc[r,v],errors='coerce').to_numpy(); z=pd.to_numeric(XA[ds].loc[SA[ds]>=tgt,v],errors='coerce').to_numpy(); u=WA[ds][SA[ds]>=tgt]; ok=~np.isnan(x); oz=~np.isnan(z); pr=lambda a,b:100*(b*f(a)).sum()/b.sum()
                bal.append((k,ds,src_,tgt,v,pr(x[ok],WA[ds][r][ok]),pr(x[ok],g[ok]),pr(z[oz],u[oz]),g.sum()**2/(g**2).sum(),int(r.sum())))
if alg=='own': print(pd.DataFrame(bal,columns=['set','data','source','target','predictor','before','weighted','target_value','ess','n']).round(1).to_string(),flush=True); pd.DataFrame(bal,columns=['set','data','source','target','predictor','before','weighted','target_value','ess','n']).to_csv(R/f'results/stage_balance_{k}.csv',index=False)
r3=S[dev]>=2; n3=int(r3.sum()); e3=int((S[dev][r3]>2).sum()); pi=float((wk*(sk>2)).sum()/(wk*(sk>=2)).sum()); print('T3 development n',n3,'events',e3,'weighted test prevalence',round(pi,4),flush=True)
def M3(e,p,g):
    a,b=wauc(e,p,g); pv=(g*e).sum()/g.sum(); c_=wauc(e,p,np.where(e==1,g*pi/pv,g*(1-pi)/(1-pv)))[1]; return a,b,c_,pv
DR={}; PT={}
def ev(lab,ds,t,p,pw=None,draws=range(B),keep=True):
    r=SA[ds]>=J[t]; e=(SA[ds][r]>J[t]).astype(float); g=WA[ds][r]*(1 if pw is None else pw)
    PT.setdefault((lab,ds,t),[]).append(M3(e,p,g)); DR.setdefault((lab,ds,t),[]).extend(M3(e,p,g*ML[ds][b][r]) for b in draws)
t0=time.time(); full={}
for t in J:
    i=dev[S[dev]>=J[t]]; full[t]=(MD[t]['pipe'],MD[t]['sel']) if alg=='own' else fit(t,i)
PF={(ds,t):prob(full[t],XA[ds].loc[SA[ds]>=J[t]]) for ds in XA for t in J}
for ds in XA:
    for t in J: ev('reported',ds,t,PF[ds,t])
    ev('mix planners',ds,'T1',PF[ds,'T1'],PW[ds,0,2]); ev('mix planners',ds,'T2',PF[ds,'T2'],PW[ds,1,2]); ev('mix planners',ds,'T3',PF[ds,'T3']); ev('mix ideators',ds,'T1',PF[ds,'T1'],PW[ds,0,1])
print('full models',round(time.time()-t0),flush=True)
# ---- one attempt classifier in nested populations
if alg=='own':
    m=fit('T1',dev,(S[dev]>2).astype(int))
    for ds in XA:
        p=prob(m,XA[ds])
        for j,nm in enumerate(('all','ideators','planners')):
            r=SA[ds]>=j; e=(SA[ds][r]>2).astype(float); PT[f'nested {nm}',ds,'attempt']=[M3(e,p[r],WA[ds][r])]; DR[f'nested {nm}',ds,'attempt']=[M3(e,p[r],WA[ds][r]*z[r]) for z in ML[ds]]
# ---- training samples of the T3 size
PD={}
for a,tn in((0,'T1'),(1,'T2')): i=dev[S[dev]>=a]; PD[tn]=prop(XK.iloc[i],(S[i]>=2).astype(int),w[i],cl[i])
blocks=np.array_split(np.arange(B),NS)
for b in range(NS):
    for a,t in((0,'T1'),(1,'T2')):
        i=dev[S[dev]>=a]; y=S[i]>a; pick=np.concatenate([rng.choice(i[y],e3,False),rng.choice(i[~y],n3-e3,False)]); m=fit(t,pick)
        q_=PD[t]/PD[t].sum(); m2=fit(t,rng.choice(i,n3,False,p=q_))
        for ds in XA:
            X=XA[ds].loc[SA[ds]>=a]; ev('size',ds,t,prob(m,X),None,blocks[b]); ev('size and mix',ds,t,prob(m2,X),PW[ds,a,2],blocks[b])
    if b in(0,9) or b%50==49: print('sample',b+1,round(time.time()-t0),flush=True)
for ds in XA:
    for lab in('size','size and mix'): DR[lab,ds,'T3']=DR['reported',ds,'T3']; PT[lab,ds,'T3']=PT['reported',ds,'T3']
rows=[]; N=('auroc','auprc','auprc_std','prev')
for (lab,ds,t),v in PT.items():
    c_=np.mean(v,0); x=np.array(DR[lab,ds,t])
    for j,n in enumerate(N): rows.append((k,alg,ds,lab,t,n,c_[j],*np.nanpercentile(x[:,j],[2.5,97.5])))
    print(k,alg,ds,lab,t,' '.join(f'{n} {c_[j]:.3f}' for j,n in enumerate(N)),flush=True)
for ds in XA:
    for lab in('reported','size','mix planners','size and mix'):
        for a,b in(('T1','T3'),('T2','T3'),('T1','T2')):
            c_=np.mean(PT[lab,ds,a],0)-np.mean(PT[lab,ds,b],0); x=np.array(DR[lab,ds,a])-np.array(DR[lab,ds,b])
            for j,n in enumerate(N): rows.append((k,alg,ds,lab,f'{a} minus {b}',n,c_[j],*np.nanpercentile(x[:,j],[2.5,97.5])))
            print('  diff',ds,lab,a,b,'%.3f (%.3f %.3f)'%rows[-4][6:],flush=True)
pd.DataFrame(rows,columns=['set','algorithm','data','analysis','stage','metric','est','lo','hi']).assign(n_train=n3,events=e3,prev_std=pi).to_csv(R/f'results/stage_checks_{k}_{alg}.csv',index=False); print('DONE',k,alg,round(time.time()-t0))
