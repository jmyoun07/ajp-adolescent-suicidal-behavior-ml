"""Separate contributions of depressive sadness, stress, and loneliness to T1 discrimination (Reviewer 1, comment 18).
The T1 model is refitted in KYRBS without each item and without combinations; hyperparameters are those tuned for the full set. Stress is missing for every YRBSS respondent.
Shares of the joint loss: average over the two orders of removal. Also: each item alone, and stress set to missing only at evaluation in KYRBS.
Usage: distress_checks.py <raw data folder> <B>; algorithm_checks.py must be run first"""
from candidate_checks import *
from joblib import Parallel,delayed
B=int(sys.argv[2]); SAD,STR,LON='M_SAD','M_STR','M_LON'
VA={'40':{'full':[],'without sadness':[SAD],'without stress':[STR],'without loneliness':[LON],'without sadness and stress':[SAD,STR],'without sadness, stress, and loneliness':[SAD,STR,LON]},'21':{'full':[],'without sadness':[SAD]}}
def ev(e,P,w,Z): return np.array([[wauc(e,p,x)[:2] for p in P] for x in [w]+[w*z for z in Z]])
if __name__=='__main__':
    d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); dev=np.concatenate([s['train'],s['tuning_validation']]); te=s['test']; Y=(S>0).astype(int); F=np.load(OC/'frame.npz',allow_pickle=True); assert XY[STR].isna().all() or XY[STR].astype(str).nunique()==1
    print('stress observed in YRBSS:',XY[STR].notna().sum(),'sadness observed:',XY[SAD].notna().mean().round(3)); O={}
    for k in VA:
        for a in('lightgbm',LR):
            p=HP[k][f'{NM["T1"]}__{a}']
            for v,rm in VA[k].items():
                L=[c for c in LL[k] if c not in rm]; sel=K.select_features_by_missingness(d.loc[s['train'],L].reset_index(drop=True),L,p['missing_threshold']); fw=w[dev]*K.weighted_class_factor(Y[dev],p['class_balance']); fw/=fw.mean(); q=make(a,p,sel); q.fit(XK.iloc[dev][sel],Y[dev],model__sample_weight=fw); pr=lambda X:q.predict_proba(X[sel])[:,1]
                O[k,a,v]=(pr(XK.iloc[te]),pr(XY))
                if v=='full':
                    o=np.load(OC/f'T1_{k}_{a}_own.npz'); print(k,a,'max difference from stored scores',np.abs(O[k,a,v][0]-o['k']).max(),np.abs(O[k,a,v][1]-o['y']).max(),flush=True)
                    if k=='40': x=XK.iloc[te].copy(); x[STR]=XY[STR].iloc[0] if a!='' else 0; O[k,a,'stress set to missing at evaluation']=(pr(x),None)
    al=lambda X,c,r=1:np.nan_to_num(r*pd.to_numeric(X[c],errors='coerce').to_numpy(float),nan=0.)
    O['40','item alone','sadness']=(al(XK.iloc[te],SAD),al(XY,SAD)); O['40','item alone','stress']=(al(XK.iloc[te],STR,-1 if np.average(al(XK.iloc[te],STR)[Y[te]==1])<np.average(al(XK.iloc[te],STR)[Y[te]==0]) else 1),None); O['40','item alone','loneliness']=(al(XK.iloc[te],LON),al(XY,LON))
    out=[]; ci=lambda v:(v[0],*np.percentile(v[1:],[2.5,97.5])); J=[]
    for i,(ds,st,wt,cl,seed) in enumerate((('KYRBS',S[te],w[te],ck[te],1),('YRBSS',sy,wy,cy,2))):
        ks=[k for k in O if O[k][i] is not None]; Z=[z.astype(np.float32) for z in DZ.replicate(cl,B,seed)]; e=(st>0).astype(float); P=[O[k][i] for k in ks]
        V=np.concatenate(Parallel(n_jobs=12)(delayed(ev)(e,P,wt,c)[0 if n==0 else 1:] if False else delayed(ev)(e,P,wt,c) for n,c in enumerate([Z[j::12] for j in range(12)])),0).reshape(-1,len(P),2); n0=[0]+[j for j in range(1,len(V)) if not np.array_equal(V[j],V[0])]; V=V[n0]; assert len(V)==B+1,len(V); X={k:V[:,j] for j,k in enumerate(ks)}
        for k in ks:
            for j,me in enumerate(('auroc','auprc')):
                out.append((*k,ds,'value',me,*ci(X[k][:,j])))
                if k[1]!='item alone' and k[2]!='full': out.append((*k,ds,'difference',me,*ci(X[k][:,j]-X[k[0],k[1],'full'][:,j])))
        for a in('lightgbm',LR):
            for j,me in enumerate(('auroc','auprc')):
                f,g,h,b=(X['40',a,v][:,j] for v in('full','without sadness','without stress','without sadness and stress')); out+=[('40',a,'sadness',ds,'average contribution',me,*ci(((f-g)+(h-b))/2)),('40',a,'stress',ds,'average contribution',me,*ci(((f-h)+(g-b))/2))]
    o=pd.DataFrame(out,columns='set algorithm variant data quantity metric est lo hi'.split()); o.to_csv(R/'results/distress_checks.csv',index=False); print(o[o.metric=='auroc'].round(4).to_string())
