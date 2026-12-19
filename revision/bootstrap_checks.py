"""Stratified cluster bootstrap for the main estimates and the subgroup analyses, and Monte Carlo stability of the limits (Reviewer 1, comment 14).
1 bootstrap_comparison.csv: limits from the previous unstratified procedure and from the stratified procedure, with two other ways to treat strata with one school.
2 subgroup_results.csv: subgroup estimates with B stratified resamples, 40 and 21 predictor models, both surveys.
3 subgroup_stability.csv: standard deviation of the limits between repeated runs of 50, 200, 1000, and 2000 resamples, drawn from a pool of M resamples.
KYRBS results of the 40 predictor models use the stored predictions of the original models. Usage: bootstrap_checks.py <raw data folder> <B> <M>; refit_sets.py must be run first"""
from common import *
import design as DZ, match_yrbss as H
from joblib import Parallel,delayed
ME=['auroc','auprc','sens','spec','f1','brier']
class Fast:
    """weighted metrics for many weight vectors after one sort"""
    def __init__(s,y,p,th):
        s.o=np.argsort(p,kind='stable'); s.y=y[s.o].astype(float); s.p=p[s.o]; s.e=np.r_[np.flatnonzero(np.diff(s.p)),len(p)-1]; s.f=s.p>=th; s.q=(s.p-s.y)**2
    def __call__(s,w):
        w=w[s.o]; a=w*s.y; cp=np.cumsum(a)[s.e]; ct=np.cumsum(w)[s.e]; cn=ct-cp; P,N=cp[-1],cn[-1]
        if P<=0 or N<=0: return [np.nan]*6
        tp=np.diff(np.r_[0,cp]); fn=np.diff(np.r_[0,cn]); TP=P-np.r_[0,cp[:-1]]; FP=N-np.r_[0,cn[:-1]]; t=a[s.f].sum(); u=w[s.f].sum()-t
        return [np.sum(tp*(np.r_[0,cn[:-1]]+fn/2))/(P*N),np.sum(tp/P*TP/np.maximum(TP+FP,1e-300)),t/P,1-u/N,2*t/(t+u+P),(w*s.q).sum()/(P+N)]
def custom(lab,B,h,seed=20261218):     # strata given by a function of the frame; single unit strata keep their unit in every resample
    u,_,_=DZ.frames()[DZ.frame_of(lab)]; ix=np.searchsorted(u,lab); g=np.random.default_rng(seed); S=[np.flatnonzero(h==k) for k in np.unique(h)]
    for _ in range(B):
        v=np.ones(len(u))
        for i in S:
            n=len(i)
            if n>1: v[i]=np.bincount(g.integers(0,n,n-1),minlength=n)*n/(n-1)
        yield v[ix]
def comp_job(key,y,p,w,r,th,gens):
    F=Fast(y,p,th); pt=F(w[r]); o=[]
    for g,M in gens.items():
        b=np.array([F(w[r]*x[r]) for x in M]); q=np.nanpercentile(b,[2.5,97.5],axis=0); o+=[(*key,g,m,pt[i],q[0,i],q[1,i],q[1,i]-q[0,i],np.nanstd(b[:,i],ddof=1)) for i,m in enumerate(ME)]
    return o
def sub_job(key,y,p,w,z,th,B,M,ML,nu,ns):
    F=Fast(y[z],p[z],th); pt=F(w[z]); b=np.array([F(w[z]*x[z]) for x in ML]); q=np.nanpercentile(b[:B],[2.5,97.5],axis=0); fail=int(np.isnan(b[:,0]).sum()); cols=[]
    R_=[(*key,int(z.sum()),int(y[z].sum()),nu,ns,fail,m,pt[i],q[0,i],q[1,i]) for i,m in enumerate(ME)]
    g=np.random.default_rng(5); ref=np.nanpercentile(b,[2.5,97.5],axis=0); S_=[]
    for n in(50,200,1000,2000):
        L=np.array([np.nanpercentile(b[g.integers(0,len(b),n)],[2.5,97.5],axis=0) for _ in range(400)])
        wd=L[:,1]-L[:,0]
        S_+=[(*key,n,m,L[:,0,i].std(),L[:,1,i].std(),np.percentile(np.abs(L[:,:,i]-ref[:,i]).max(1),95),np.percentile(wd[:,i]/(ref[1,i]-ref[0,i]),2.5),np.percentile(wd[:,i]/(ref[1,i]-ref[0,i]),97.5),ref[0,i],ref[1,i]) for i,m in enumerate(ME)]
    return R_,S_
if __name__=='__main__':
    PK=Path(sys.argv[1]); B=int(sys.argv[2]); M=int(sys.argv[3]); T=['T1','T2','T3']; N={t.name[:2]:t.name for t in K.TRANSITIONS}
    Z=dict(np.load(R/'results/predictor_set_scores.npz')); res=pd.read_csv(R/'results/predictor_set_results.csv',dtype={'set':str}); d,w,m,s=load_kyrbs(); y=H.match(load_yrbss(),H.raw(R),'lower'); lab=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy(str); te=s['test']; S=d.sui_stage_highest.to_numpy()
    X=dict(KYRBS=(S[te],w[te],lab[te],d.iloc[te][['SEX','GRADE']].apply(pd.to_numeric).reset_index(drop=True)),YRBSS=(Z['st'],Z['w'],DZ.ylab(y)[Z['yi']],y.iloc[Z['yi']][['SEX','GRADE']].apply(pd.to_numeric).reset_index(drop=True)))
    kp=pd.read_csv(PK/'07_row_level_predictions_REVIEW_BEFORE_UPLOAD/kyrbs_internal_test_predictions.csv'); P={}
    th={(k,t):float(res[(res['set']==k)&(res.stage==t)].threshold.iloc[0]) for k in('40','28','21') for t in T}
    for j,t in enumerate(T):
        for k in('40','28','21'):
            for ds in X:
                r=X[ds][0]>=j; v=np.full(len(r),np.nan); v[r]=Z[f'{k}|{t}|'+('KYRBS' if ds=='KYRBS' else 'YRBSS matched')]; P[k,t,ds]=v
        z=kp[(kp.transition==N[t])&(kp.threshold.round(9)==round(th['40',t],9))]; z=z[z.model==z.model.iloc[0]]; rows=np.flatnonzero(m&(S>=j))[z.row_id.to_numpy()]; assert (S[rows]>j).astype(int).tolist()==z.y_true.tolist(); pos=pd.Series(np.arange(len(te)),index=te); ix=pos.loc[rows].to_numpy(); v=np.full(len(te),np.nan); v[ix]=z.predicted_probability.to_numpy(); r=X['KYRBS'][0]>=j; assert (~np.isnan(v)==r).all(); print(t,z.model.iloc[0],'largest difference between stored and refitted scores',np.abs(v-P['40',t,'KYRBS'])[r].max().round(4)); P['40 original',t,'KYRBS']=v; th['40 original',t]=th['40',t]
    G={}
    for ds,(st,wt,lb,_) in X.items():
        u,h,o=DZ.frames()[DZ.frame_of(lb)]; a=dict(previous=np.array(list(DZ.unstratified(lb if ds=='KYRBS' else np.array([x.split('_')[1] for x in lb]),B)),np.float32),stratified=np.array(list(DZ.replicate(lb,B)),np.float32))
        if ds=='KYRBS': gg=pd.Series(h).str.rsplit('_',n=1).str[0].to_numpy(); a.update({'strata not collapsed':np.array(list(custom(lb,B,o)),np.float32),'year and school type only':np.array(list(custom(lb,B,gg)),np.float32)})
        else: a['units nested, unstratified']=np.array(list(DZ.unstratified(lb,B)),np.float32)
        G[ds]=a
    J=[]
    for (k,t,ds),p in P.items():
        st,wt,_,_=X[ds]; j=T.index(t); r=st>=j; J.append(delayed(comp_job)((k,t,ds),(st[r]>j).astype(float),p[r],wt,r,th[k,t],G[ds]))
    c=pd.DataFrame(sum(Parallel(4)(J),[]),columns='set stage data method metric est lo hi width se'.split()); c.to_csv(R/'results/bootstrap_comparison.csv',index=False)
    q=c.set_index(['set','stage','data','metric','method']).width.unstack(); q=q.div(q.previous,axis=0); print(q.groupby(['data']).describe().T.round(3).to_string())
    del G; RR,SS=[],[]
    for ds,(st,wt,lb,C) in X.items():
        ML=np.array(list(DZ.replicate(lb,max(B,M))),np.float32); ML.setflags(write=False); u,h,o=DZ.frames()[DZ.frame_of(lb)]; sm=dict(zip(u,o)); J=[]
        for k in(('40 original','21') if ds=='KYRBS' else ('40','21')):
            for j,t in enumerate(T):
                r=st>=j; e=(st>j).astype(float)
                for g,c_,L in(('Sex','SEX',((1,'Male'),(2,'Female'))),('GRADE','GRADE',tuple((a,f'Mapped grade {a}') for a in(3,4,5,6)))):
                    for a,n in L: z=r&(C[c_].to_numpy(float)==a); J.append(delayed(sub_job)((k[:2],ds,t,g,n),e,P[k,t,ds],wt,z,th[k,t],B,M,ML,len(set(lb[z])),len({sm[x] for x in lb[z]})))
        for a,b in Parallel(4)(J): RR+=a; SS+=b
    f=pd.DataFrame(RR,columns='set data stage subgroup level n events units strata failed metric est lo hi'.split()); f.to_csv(R/'results/subgroup_results.csv',index=False); S_=pd.DataFrame(SS,columns='set data stage subgroup level resamples metric sd_lo sd_hi error95 ratio_lo ratio_hi ref_lo ref_hi'.split()); S_.to_csv(R/'results/subgroup_stability.csv',index=False)
    print('failed',f.failed.max(),'min events',f.events.min(),'min units',f.units.min()); print(S_.assign(sd=S_[['sd_lo','sd_hi']].max(axis=1)).groupby(['metric','resamples'])[['sd','error95','ratio_lo','ratio_hi']].agg({'sd':['median','max'],'error95':['median','max'],'ratio_lo':'min','ratio_hi':'max'}).round(4).to_string())
