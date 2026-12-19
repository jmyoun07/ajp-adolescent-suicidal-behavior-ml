"""Do the same predicted probabilities and the same Korean cut points describe the same risk in both surveys? (Reviewer 1, comment 20)
Fifths of predicted probability are defined in the KYRBS test split (survey weighted) and applied unchanged to YRBSS. Observed to expected ratio by sex and grade.
Usage: strata_checks.py <raw data folder> <B>; refit_sets.py and algorithm_checks.py must be run first"""
from candidate_checks import *
from joblib import Parallel,delayed
B=int(sys.argv[2]); ci=lambda v:(v[0],*np.nanpercentile(v[1:],[2.5,97.5]))
def cell(k,t,ds,e,p,wt,cl,seed,cut,G,th):
    W=np.array([wt]+[wt*z for z in DZ.replicate(cl,B,seed)]); b=np.digitize(p,cut); o=[]; s=W.sum(1)
    for i in range(5):
        m=b==i; n=W[:,m].sum(1); o+=[(k,t,ds,f'fifth {i+1}','share',*ci(n/s)),(k,t,ds,f'fifth {i+1}','observed',*ci(W[:,m]@e[m]/n)),(k,t,ds,f'fifth {i+1}','predicted',*ci(W[:,m]@p[m]/n))]
    for g,m in G.items(): o.append((k,t,ds,g,'oe',*ci(W[:,m]@e[m]/(W[:,m]@p[m])))); o.append((k,t,ds,g,'auroc',*ci(np.array([wauc(e[m],p[m],x[m])[0] for x in W]))))
    f=p>=th; o+=[(k,t,ds,'Korean threshold','flagged',*ci(W[:,f].sum(1)/s)),(k,t,ds,'Korean threshold','ppv',*ci(W[:,f]@e[f]/W[:,f].sum(1))),(k,t,ds,'Korean threshold','event',*ci(W@e/s))]
    return o
if __name__=='__main__':
    d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); te=s['test']; Q=np.load(R/'results/predictor_set_scores.npz'); J=[]; num=lambda X,c:pd.to_numeric(X[c],errors='coerce').to_numpy(float)
    for k in('21','40'):
        for j,t in enumerate(T):
            r=S[te]>=j; pk=Q[f'{k}|{t}|KYRBS']; i=np.argsort(pk); c=np.cumsum(w[te][r][i]); cut=pk[i][np.searchsorted(c,c[-1]*np.array([.2,.4,.6,.8]))]; th=float(BM[k].calibration_threshold[t])
            for ds,X,st,p,wt,cl,seed in(('KYRBS',XK.iloc[te],S[te],pk,w[te],ck[te],1),('YRBSS',XY,sy,Q[f'{k}|{t}|YRBSS matched'],wy,cy,2)):
                q=st>=j; sx,gr=num(X,'SEX')[q],num(X,'GRADE')[q]; G={'all':np.ones(q.sum(),bool),'male':sx==1,'female':sx==2}|{f'grade {int(g)+6}':gr==g for g in(3,4,5,6)}; J.append((k,t,ds,(st[q]>j).astype(float),p,wt[q],cl[q],seed,cut,G,th))
    o=pd.DataFrame([x for z in Parallel(n_jobs=6,batch_size=1)(delayed(cell)(*a) for a in J) for x in z],columns='set stage data group metric est lo hi'.split()); o.to_csv(R/'results/strata_checks.csv',index=False)
    print(o.assign(v=[f'{a:.3f}({b:.3f},{c:.3f})' for a,b,c in zip(o.est,o.lo,o.hi)]).pivot(index=['set','stage','group','metric'],columns='data',values='v').to_string())
