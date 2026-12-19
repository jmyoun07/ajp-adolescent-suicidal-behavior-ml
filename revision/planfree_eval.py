"""Two stage framework without the plan item compared with the three stage framework (Reviewer 2, comment 1).
Usage: planfree_eval.py <folder with staged_primary.joblib of the 21 predictor models> <bootstrap resamples>"""
import joblib
from common import *
import design as DZ, match_yrbss as H
from inclusive_tune import load_inclusive
from planfree_tune import tasks
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
B=int(sys.argv[2]); d,w,m,s,g=load_inclusive(); s0=load_kyrbs()[3]; y0=load_yrbss(); y=H.match(y0,H.raw(R),'lower'); wy=K.normalized_weight(y.W); cy=DZ.ylab(y)
XK=K.clean_x_for_model(d[PREDS]); XY=K.clean_x_for_model(y[PREDS]); v=lambda x,c:x[c].to_numpy(float)
def wauc(yy,p,wt):
    o=np.argsort(p,kind='mergesort'); yy,p,wt=yy[o].astype(float),p[o],wt[o]; e=np.r_[np.flatnonzero(np.diff(p)),len(p)-1]; cp=np.cumsum(wt*yy)[e]; cn=np.cumsum(wt*(1-yy))[e]; tp=np.diff(np.r_[0,cp]); fn=np.diff(np.r_[0,cn])
    TP=cp[-1]-np.r_[0,cp[:-1]]; FP=cn[-1]-np.r_[0,cn[:-1]]; return np.sum(tp*(np.r_[0,cn[:-1]]+fn/2))/(cp[-1]*cn[-1]),np.sum(tp/cp[-1]*TP/np.maximum(TP+FP,1e-300))
def met(yy,p,f,wt,o,k,prob=True):
    o[k+('auroc',)],o[k+('auprc',)]=wauc(yy,p,wt); pv=(wt*yy).sum()/wt.sum(); o[k+('prev',)]=pv
    if f is not None: o[k+('sens',)]=(wt*yy*f).sum()/(wt*yy).sum(); o[k+('spec',)]=(wt*~yy*~f).sum()/(wt*~yy).sum(); o[k+('flag',)]=(wt*f).sum()/wt.sum(); o[k+('ppv',)]=(wt*yy*f).sum()/(wt*f).sum()
    if prob: b=(wt*(p-yy)**2).sum()/wt.sum(); o[k+('brier',)]=b; o[k+('skill',)]=1-b/(pv*(1-pv)); o[k+('oe',)]=(wt*yy).sum()/(wt*p).sum()
def platt(p,yy,wt): f=lambda q:logit(np.clip(q,1e-6,1-1e-6)).reshape(-1,1); l=LogisticRegression(C=np.inf,max_iter=1000).fit(f(p),yy,sample_weight=wt); return lambda q:l.predict_proba(f(q))[:,1]
P=lambda b,X:b['pipe'].predict_proba(X[b['sel']])[:,1]
rows=[]; nr=[]; meta={}
def boot(fn,cl,wt,name,pairs=()):
    pt=fn(wt); bs=pd.DataFrame([fn(wt*z) for z in DZ.replicate(cl,B)])
    for k in pt: rows.append((name,*k,pt[k],*np.nanpercentile(bs[k].to_numpy(float),[2.5,97.5])))
    for lab,a,b in pairs: rows.append((name,*lab,pt[a]-pt[b],*np.nanpercentile((bs[a]-bs[b]).to_numpy(float),[2.5,97.5])))
# composition of the cohorts
def comp(x):
    i,p,a=v(x,'sui_ideation'),v(x,'sui_plan'),v(x,'sui_attempt')
    def f(wt):
        o={}; S=lambda z:(wt*z).sum(); ans=~np.isnan(i)&~np.isnan(a); ok,_=tasks(x)['A1']; full=ans&~np.isnan(p)
        o['comp','all','excluded_two_stage','pct']=S(~ok)/wt.sum(); o['comp','attempters','excluded_two_stage','pct']=S((a==1)&ans&~ok)/S((a==1)&ans)
        o['comp','attempters_complete','excluded_three_stage','pct']=S((a==1)&full&~((i==1)&(p==1)))/S((a==1)&full)
        for n,q in(('plan',(i==1)&(p==1)),('no_plan',(i==1)&(p==0))): o['comp','attempt_given_'+n,'all','pct']=S(q&(a==1))/S(q&~np.isnan(a))
        o['comp','attempt_ratio','plan_vs_no_plan','ratio']=o['comp','attempt_given_plan','all','pct']/o['comp','attempt_given_no_plan','all','pct']
        o['comp','attempting_ideators','no_plan','pct']=S((i==1)&(p==0)&(a==1))/S((i==1)&(a==1)&~np.isnan(p)); return o
    ok,_=tasks(x)['A1']; ans=~np.isnan(i)&~np.isnan(a); return f,dict(total=len(x),missing_ideation_or_attempt=int((~ans).sum()),attempt_without_ideation=int((ans&(a==1)&(i==0)).sum()),included=int(ok.sum()),ideators=int((ok&(i==1)).sum()),attempts=int((ok&(a==1)).sum()),attempters=int((a==1).sum()),blank_plan=int((ok&np.isnan(p)).sum()),unplanned=int((ok&(p==0)&(a==1)).sum()))
for n,x,wt,cl in(('KYRBS',d,w,g),('YRBSS',y,wy,cy)):
    f,c=comp(x); boot(f,cl,wt,n+'_cohort'); nr+=[(n+'_cohort',k,q) for k,q in c.items()]; print(n,c,flush=True)
for k in('40','21'):
    S=joblib.load((R/'results' if k=='40' else Path(sys.argv[1]))/'staged_primary.joblib'); A={'A1':joblib.load(R/f'results/planfree_A1_{k}.joblib'),'A2':joblib.load(R/('results/incl_IA.joblib' if k=='40' else 'results/planfree_A2_21.joblib'))}
    tk=tasks(d); c=s['calibration']; c0=s0['calibration']; TH={}; PL={}
    for t in A: r=c[tk[t][0][c]]; q=P(A[t],XK.iloc[r]); e=tk[t][1][r].astype(int); TH[t]=K.optimize_threshold_balanced_accuracy(e,q,w[r])[0]; PL[t]=platt(q,e,w[r])
    hs=d.sui_stage_highest.to_numpy()
    for j,t in enumerate(('T1','T2','T3')): r=c0[hs[c0]>=j]; PL[t]=platt(P(S[t],XK.iloc[r]),(hs[r]>j).astype(int),w[r]); TH[t]=S[t]['thr_stored'] if 'thr_stored' in S[t] else S[t]['thr']
    meta[k]=dict(thr=TH,best={t:A[t]['model'] for t in A},val={t:{a:b['val'] for a,b in A[t]['search'].items()} for t in A},params={t:A[t]['search'][A[t]['model']]['params'] for t in A}); print(k,meta[k]['best'],meta[k]['thr'],flush=True)
    for n,x,X,wt,cl,ix in(('KYRBS',d,XK,w,g,s['test']),('YRBSS',y,XY,wy,cy,np.arange(len(y)))):
        x,X,wt,cl=x.iloc[ix],X.iloc[ix],wt[ix],cl[ix]; tt=tasks(x); ok=tt['A1'][0]; x,X,wt,cl=x[ok],X[ok],wt[ok],cl[ok]; i,p,a=(v(x,'sui_'+q) for q in('ideation','plan','attempt')); I,E=i==1,a==1
        q={t:P(A[t],X) for t in A}|{t:P(S[t],X) for t in('T1','T2','T3')}; ra=PL['A1'](q['A1'])*PL['A2'](q['A2']); rt=PL['T1'](q['T1'])*PL['T2'](q['T2'])*PL['T3'](q['T3'])
        fa=(q['A1']>=TH['A1'])&(q['A2']>=TH['A2']); ft=(q['T1']>=TH['T1'])&(q['T2']>=TH['T2'])&(q['T3']>=TH['T3'])
        nr+=[(n+'_'+k,a_,int(b_)) for a_,b_ in(('n',len(x)),('ideators',I.sum()),('attempts',E.sum()))]
        def fn(z):
            o={}; met(I,q['A1'],q['A1']>=TH['A1'],z,o,('two_stage','A1',k)); met(I,q['T1'],q['T1']>=TH['T1'],z,o,('three_stage','T1',k)); met(E[I],q['A2'][I],q['A2'][I]>=TH['A2'],z[I],o,('two_stage','A2',k)); met(E[I],PL['A2'](q['A2'][I]),None,z[I],o,('two_stage','A2 recalibrated',k))
            met(E,ra,fa,z,o,('two_stage','attempt',k)); met(E,rt,ft,z,o,('three_stage','attempt',k))
            for l,r in(('plan',p==1),('no_plan',p==0)):
                z1=E&r; z0=I&~E&r
                for nm,f,pr in(('two_stage',fa,ra),('three_stage',ft,rt)): o[nm,'detected '+l,k,'sens']=(z*z1*f).sum()/(z*z1).sum(); u=z1|~E; o[nm,'detected '+l,k,'auroc']=wauc(z1[u],pr[u],z[u])[0]
                u=z1|z0; o['two_stage','A2 among '+l,k,'auroc']=wauc(z1[u],q['A2'][u],z[u])[0]
            return o
        pr=[(('difference',e,k,mm),('two_stage',c_,k,mm),('three_stage',e,k,mm)) for e,c_ in(('T1','A1'),('attempt','attempt')) for mm in('auroc','brier','oe','sens','flag')]+[(('difference','detected '+l,k,mm),('two_stage','detected '+l,k,mm),('three_stage','detected '+l,k,mm)) for l in('plan','no_plan') for mm in('sens','auroc')]
        boot(fn,cl,wt,n,pr); print(n,k,'done',flush=True)
O=pd.DataFrame(rows,columns=['data','framework','task','set','metric','est','lo','hi']); out=R/('results' if B>=1000 else 'smoke'); O.to_csv(out/'planfree_results.csv',index=False); pd.DataFrame(nr,columns=['data','group','n']).to_csv(out/'planfree_counts.csv',index=False); json.dump(meta,open(out/'planfree_meta.json','w'),indent=1,default=float)
