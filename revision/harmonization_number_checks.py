"""Mapping quality and number of predictors separated, and calibration of all algorithms and subgroups (Editorial comments 4 and 5).
number <D>:  starting from the 28 predictors available in YRBSS, the 7 proxies are removed, or D random sets of 7 of the 21 comparable predictors. Algorithm and hyperparameters
             (tuned for the 28 predictors) are constant. Change in AUROC in the KYRBS test split and in YRBSS.
cal <B>:     skill score, O/E ratio, calibration intercept and slope of all six algorithms (40 and 21 predictors) and of the selected 21 predictor models by sex and grade.
Usage: harmonization_number_checks.py <raw data folder> <n> number|cal; candidate_checks.py must be run first"""
import sys; N,MODE=int(sys.argv[2]),sys.argv[3]
src0=open('candidate_checks.py',encoding='utf-8').read(); exec(src0[:src0.index("if __name__==")].replace('Path(__file__)','Path("candidate_checks.py").resolve()'))
import joblib
from joblib import Parallel,delayed
from class_balance_checks import irls,lg as lgt
ex=lambda x:1/(1+np.exp(-x))
def one(t,a,nm,p,sel,XA,Y,fw,XB,eb,wb,XC,ec,wc):
    q=K.build_pipeline(a,p,sel)
    if a!=LR: q.steps[-1][1].set_params(n_jobs=1)
    q.fit(XA[sel],Y,model__sample_weight=fw); return t,a,nm,len(sel),wauc(eb,q.predict_proba(XB[sel])[:,1],wb)[0],wauc(ec,q.predict_proba(XC[sel])[:,1],wc)[0]
def number():
    d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); F={'28':('02_sensitivity_analyses/28predictors_direct_derived_proxy','kyrbs2020_2024_28predictor_list.csv'),'21':('02_sensitivity_analyses/21predictors_direct_derived','kyrbs2020_2024_21predictor_list.csv')}
    L={k:pd.read_csv(PK/'04_metadata'/v[1],encoding='utf-8-sig').iloc[:,0].tolist() for k,v in F.items()}; hp=json.load(open(PK/F['28'][0]/'kyrbs_internal/best_hyperparameters.json')); px=[c for c in L['28'] if c not in L['21']]; assert len(px)==7 and set(L['21'])<set(L['28']); print('proxies',px)
    g=np.random.default_rng(31); R7=[]
    while len(R7)<N:
        c=tuple(sorted(g.choice(21,7,replace=False)))
        if c not in R7: R7.append(c)
    dev=np.concatenate([s['train'],s['tuning_validation']]); rows=[]
    for j,t in enumerate(T):
        tr=dev[S[dev]>=j]; te=s['test'][S[s['test']]>=j]; r=sy>=j; Y=(S[tr]>j).astype(int); jb=[]
        for a in('lightgbm',LR):
            p=hp[f'{NM[t]}__{a}']; fw=w[tr]*K.weighted_class_factor(Y,p['class_balance']); fw/=fw.mean()
            for nm,dr in [('none',[]),('proxies',px)]+[(f'random {i}',[L['21'][c] for c in z]) for i,z in enumerate(R7)]: jb.append((t,a,nm,p,[c for c in L['28'] if c not in dr],XK.iloc[tr],Y,fw,XK.iloc[te],(S[te]>j).astype(float),w[te],XY.loc[r],(sy[r]>j).astype(float),wy[r]))
        rows+=Parallel(n_jobs=10,batch_size=1)(delayed(one)(*x) for x in jb); print(t,'done',flush=True)
    z=pd.DataFrame(rows,columns='stage algorithm removed n kyrbs yrbss'.split()); b=z[z.removed=='none'].set_index(['stage','algorithm']); ix=pd.MultiIndex.from_frame(z[['stage','algorithm']])
    for c in('kyrbs','yrbss'): z['d_'+c]=z[c].to_numpy()-b[c].reindex(ix).to_numpy()
    z['removed_predictors']=[';'.join(px if n=='proxies' else [] if n=='none' else [L['21'][c] for c in R7[int(n.split()[1])]]) for n in z.removed]; z.to_csv(R/'results/harmonization_number.csv',index=False)
    o=[]
    for (t,a),q in z.groupby(['stage','algorithm']):
        P=q[q.removed=='proxies'].iloc[0]; r=q[q.removed.str.startswith('random')]; sad=r.removed_predictors.str.contains('M_SAD')
        for nm,x in(('all draws',r),('depressive sadness removed',r[sad]),('depressive sadness kept',r[~sad])):
            o.append((t,a,nm,len(x),P.d_kyrbs,P.d_yrbss,x.d_kyrbs.mean(),*x.d_kyrbs.quantile([.025,.975]),x.d_yrbss.mean(),*x.d_yrbss.quantile([.025,.975]),(x.d_yrbss<=P.d_yrbss).mean(),(x.d_yrbss-x.d_kyrbs).mean(),*(x.d_yrbss-x.d_kyrbs).quantile([.025,.975]),P.d_yrbss-P.d_kyrbs))
    o=pd.DataFrame(o,columns='stage algorithm draws n proxy_kyrbs proxy_yrbss rnd_kyrbs k_lo k_hi rnd_yrbss y_lo y_hi share_below rnd_gap g_lo g_hi proxy_gap'.split()); o.to_csv(R/'results/harmonization_number_summary.csv',index=False); print(o.round(3).to_string())
def met(e,p,w):
    W=w.sum(); m=(w*e).sum()/W; b=(w*(p-e)**2).sum()/W; u=m*(1-m); l=lgt(p); o=np.ones((len(e),1)); return b,u,100*(1-b/u),m*W/(w*p).sum(),irls(o,e,w,l)[0],irls(np.c_[o,l],e,w)[1]
ME4=['brier','reference','skill','oe','intercept','slope']
def cell(key,e,ps,w,Z):
    P=np.array([[met(e,p,x) for p in ps] for x in [w]+[w*z for z in Z]]); return [(*key,('before','after KYRBS recalibration')[i],ME4[j],P[0,i,j],*np.nanpercentile(P[1:,i,j],[2.5,97.5])) for i in range(len(ps)) for j in range(6)]
def cal():
    d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); te,ca=s['test'],s['calibration']; SP={'40':joblib.load(R/'results/staged_primary.joblib'),'21':joblib.load(R.parent/'repo21/results/staged_primary.joblib')}
    y=H.match(load_yrbss(),H.raw(R),'lower'); inc=np.flatnonzero((y.sui_pattern_inconsistent==0).to_numpy()); num=lambda x:pd.to_numeric(x,errors='coerce').to_numpy(float); G={'KYRBS':{c:num(d.iloc[te][c]) for c in('SEX','GRADE')},'YRBSS':{c:num(y.iloc[inc][c]) for c in('SEX','GRADE')}}
    D={'KYRBS':(S[te],w[te],ck[te],1),'YRBSS':(sy,wy,cy,2)}; ZZ={k:list(DZ.replicate(v[2],N,v[3])) for k,v in D.items()}; J=[]
    for k in SETS:
        for j,t in enumerate(T):
            for a in ALG:
                g=np.load(C/f'{t}_{k}_{a}.npz'); q={'cal':g['cal'],'KYRBS':g['k'],'YRBSS':g['y']}; se=a==BM[k].model[t]
                if se: b=SP[k][t]; pr=lambda X:b['pipe'].predict_proba(X[b['sel']])[:,1]; q={'cal':pr(XK.iloc[ca]),'KYRBS':pr(XK.iloc[te]),'YRBSS':pr(XY)}
                rc=S[ca]>=j; b0=irls(np.c_[np.ones(rc.sum()),lgt(q['cal'][rc])],(S[ca][rc]>j).astype(float),w[ca][rc])
                for ds,(st,wt,cl,_) in D.items():
                    r=st>=j; e=(st>j).astype(float); ps=[q[ds],ex(b0[0]+b0[1]*lgt(q[ds]))]; J.append(((k,ds,t,a,se,'All'),e[r],[p[r] for p in ps],wt[r],[z[r] for z in ZZ[ds]]))
                    if se and k=='21':
                        for nm,c,v in(('Male','SEX',1),('Female','SEX',2),*((f'Grade {x}','GRADE',x) for x in(3,4,5,6))): r=(st>=j)&(G[ds][c]==v); J.append(((k,ds,t,a,se,nm),e[r],[p[r] for p in ps[:1]],wt[r],[z[r] for z in ZZ[ds]]))
    z=pd.DataFrame([x for o in Parallel(n_jobs=6,batch_size=1)(delayed(cell)(*x) for x in J) for x in o],columns='set data stage algorithm selected subgroup probabilities metric est lo hi'.split()); z.to_csv(R/'results/calibration_all.csv',index=False)
    v=z.assign(x=[f'{a:.2f}({b:.2f},{c:.2f})' for a,b,c in zip(z.est,z.lo,z.hi)]).pivot(index=['set','data','stage','algorithm','selected','subgroup','probabilities'],columns='metric',values='x'); print(v[['skill','oe','intercept','slope']].to_string())
dict(number=number,cal=cal)[MODE]()
