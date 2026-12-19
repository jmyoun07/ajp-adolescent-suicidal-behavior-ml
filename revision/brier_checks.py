"""Brier score against a prevalence only reference, calibration intercept and slope, and score decomposition (Reviewer 1, comment 16).
Reference: the weighted event proportion of the evaluated data as a constant prediction (Brier score p(1 - p)); for YRBSS also the KYRBS development proportion.
Intercept: calibration in the large (logit of the prediction as offset); slope: coefficient of the logit. Decomposition (isotonic regression, weighted):
Brier score = reference (uncertainty) + miscalibration - discrimination. YRBSS updates are cross fitted in five folds of primary sampling units.
Usage: brier_checks.py <raw data folder> <B>; refit_sets.py must be run first"""
import joblib
from common import *
import design as DZ
import match_yrbss as H
from class_balance_checks import irls,lg,ex,SETS
from sklearn.isotonic import IsotonicRegression
from joblib import Parallel,delayed
PK=Path(sys.argv[1]); B=int(sys.argv[2]); T=['T1','T2','T3']
ME=['brier','reference','difference','skill','miscalibration','discrimination','oe','intercept','slope','brier_kyrbs_reference','skill_kyrbs_reference']
def met(e,p,w,k0):
    W=w.sum(); m=(w*e).sum()/W; b=(w*(p-e)**2).sum()/W; u=m*(1-m); r=w>0; c=IsotonicRegression(y_min=0,y_max=1).fit(p[r],e[r],sample_weight=w[r]).predict(p[r]); s=(w[r]*(c-e[r])**2).sum()/W; k=(w*(k0-e)**2).sum()/W; l=lg(p); one=np.ones((len(e),1))
    return b,u,b-u,1-b/u,b-s,u-s,m*W/(w*p).sum(),irls(one,e,w,l)[0],irls(np.c_[one,l],e,w)[1],k,1-b/k
def cell(k,t,ds,e,w,cl,V,k0,seed):
    R_=[w]+[w*x for x in DZ.replicate(cl,B,seed)]; o=[]; P=np.array([[met(e,p,x,k0) for p in V.values()] for x in R_])
    for i,v in enumerate(V):
        for j,m in enumerate(ME): o.append((k,t,ds,v,'value',m,P[0,i,j],*np.percentile(P[1:,i,j],[2.5,97.5]))); o.append((k,t,ds,v,'change',m,P[0,i,j]-P[0,0,j],*np.percentile(P[1:,i,j]-P[1:,0,j],[2.5,97.5])))
    return o
if __name__=='__main__':
    d,w,m,s=load_kyrbs(); y=H.match(load_yrbss(),H.raw(R),'lower'); XK=K.clean_x_for_model(d[PREDS]); S=d.sui_stage_highest.to_numpy(); inc=np.flatnonzero((y.sui_pattern_inconsistent==0).to_numpy()); sy=y.sui_stage_highest.fillna(-1).astype(int).to_numpy()[inc]; wy=K.normalized_weight(y.W)[inc]; cy=DZ.ylab(y)[inc]; ck=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy(str)
    Q=np.load(R/'results/predictor_set_scores.npz'); dev=np.concatenate([s['train'],s['tuning_validation']]); MD={'40':R/'results/staged_primary.joblib','28':R/'results/staged_28.joblib','21':R.parent/'repo21/results/staged_primary.joblib'}; J=[]
    for k,f in MD.items():
        M=joblib.load(f)
        for j,t in enumerate(T):
            ix=lambda v:v[S[v]>=j]; ca,te,dv=ix(s['calibration']),ix(s['test']),ix(dev); b=M[t]; pr=lambda i:b['pipe'].predict_proba(XK.iloc[i][b['sel']])[:,1]; pc=pr(ca); assert np.abs(pr(te)-Q[f'{k}|{t}|KYRBS']).max()<1e-9
            yc=(S[ca]>j).astype(float); pl=irls(np.c_[np.ones(len(ca)),lg(pc)],yc,w[ca]); f1=lambda q:ex(pl[0]+pl[1]*lg(q)); k0=np.average(S[dv]>j,weights=w[dv]); r=sy>=j
            for ds,e,q,wt,cl,seed in(('KYRBS',(S[te]>j).astype(float),Q[f'{k}|{t}|KYRBS'],w[te],ck[te],1),('YRBSS',(sy[r]>j).astype(float),Q[f'{k}|{t}|YRBSS matched'],wy[r],cy[r],2)):
                V={'original':q,'KYRBS recalibration':f1(q)}
                if ds=='YRBSS':
                    cf=np.array([x.split('_')[1] for x in cl]); u=np.random.default_rng(13).permutation(np.unique(cf)); fo=dict(zip(u,np.arange(len(u))%5)); fo=np.array([fo[c] for c in cf]); a,c=np.zeros(len(e)),np.zeros(len(e))
                    for v in range(5): i,o=fo!=v,fo==v; b0=irls(np.ones((i.sum(),1)),e[i],wt[i],lg(q[i]))[0]; b2=irls(np.c_[np.ones(i.sum()),lg(q[i])],e[i],wt[i]); a[o]=ex(b0+lg(q[o])); c[o]=ex(b2[0]+b2[1]*lg(q[o]))
                    V|={'YRBSS intercept update':a,'YRBSS logistic recalibration':c}
                J.append((k,t,ds,e,wt,cl,V,k0,seed))
    o=pd.DataFrame([x for z in Parallel(n_jobs=12,batch_size=1)(delayed(cell)(*a) for a in J) for x in z],columns='set stage data probabilities kind metric est lo hi'.split()); o.to_csv(R/'results/brier_checks.csv',index=False)
    v=o[o.kind=='value']; z=v.assign(x=[f'{a:.3f}({b:.3f},{c:.3f})' for a,b,c in zip(v.est,v.lo,v.hi)]).pivot(index=['set','stage','data','probabilities'],columns='metric',values='x')[ME]; print(z.to_string())
