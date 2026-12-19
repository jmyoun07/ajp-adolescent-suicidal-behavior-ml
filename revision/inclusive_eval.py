"""Effect of the hierarchy exclusions: composition, frozen original models in the population that keeps every response
pattern, and models redeveloped without exclusions. Usage: inclusive_eval.py <bootstrap resamples>"""
import joblib
from common import *
import design as DZ
from inclusive_tune import load_inclusive,tasks
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
B=int(sys.argv[1]); T=['T1','T2','T3']; I=['I1','I2','I3']; PUB=dict(T1=0.09614743619928279,T2=0.4924097564986978,T3=0.34670375227928163)
d,w,m,s,g=load_inclusive(); y=load_yrbss(); wy=K.normalized_weight(y.W); s0=load_kyrbs()[3]
full=y[['sui_ideation','sui_plan','sui_attempt']].notna().all(axis=1).to_numpy(); att=y.sui_attempt.notna().to_numpy()
def pat(x):
    i,p,a=(x[c].to_numpy(float)==1 for c in('sui_ideation','sui_plan','sui_attempt'))
    return np.select([i&p&a,i&~p&a,~i&a,i&p&~a,~i&p&~a,i&~p&~a],['planned_attempt','unplanned_attempt','attempt_no_ideation','plan','plan_no_ideation','ideation'],'none')
def stage(x): i,p,a=(x[c].to_numpy(float)==1 for c in('sui_ideation','sui_plan','sui_attempt')); return np.select([a,p,i],[3,2,1],0)
XK=K.clean_x_for_model(d[PREDS]); XY=K.clean_x_for_model(y[PREDS]); mk=lambda x,X,ix,wt,cl:dict(X=X.iloc[ix],st=stage(x)[ix],pat=pat(x)[ix],w=wt[ix],cl=cl[ix],con=(x.sui_pattern_inconsistent==0).to_numpy()[ix],x=x.iloc[ix],ix=ix)
cy=DZ.ylab(y)
D=dict(cal0=mk(d,XK,s0['calibration'],w,g),cal=mk(d,XK,s['calibration'],w,g),KYRBS=mk(d,XK,s['test'],w,g),YRBSS=mk(y,XY,np.flatnonzero(full),wy,cy),YRBSS_attempt_observed=mk(y,XY,np.flatnonzero(att),wy,cy))
M=joblib.load(R/'results/staged_primary.joblib'); M.update({k:joblib.load(R/f'results/incl_{k}.joblib') for k in I+['IA','IU']}); M['C2']=joblib.load(R/'results/comp_plan.joblib')['best']; M['C3']=joblib.load(R/'results/comp_attempt.joblib')['best']; F4=joblib.load(R/'results/comp_multi.joblib')['best']
P=lambda b,X:b['pipe'].predict_proba(X[b['sel']])
for v in D.values(): v['p']={k:P(b,v['X'])[:,1] for k,b in M.items()}; q=P(F4,v['X']); v['p'].update(F1=q[:,1:].sum(1),F2=q[:,2:].sum(1),F3=q[:,3])
def platt(p,yy,wt): f=lambda q:logit(np.clip(q,1e-6,1-1e-6)).reshape(-1,1); l=LogisticRegression(C=np.inf,max_iter=1000).fit(f(p),yy,sample_weight=wt); return lambda q:l.predict_proba(f(q))[:,1]
c0,c1=D['cal0'],D['cal']; pl={}
for k in range(3):   # frozen models: Platt fit in the original calibration split; redeveloped models: inclusive calibration split
    r0=c0['st']>=k; r1=c1['st']>=k; pl[T[k]]=platt(c0['p'][T[k]][r0],c0['st'][r0]>k,c0['w'][r0]); pl[I[k]]=platt(c1['p'][I[k]][r1],c1['st'][r1]>k,c1['w'][r1])
    for z,n in(('C','binary'),('F','flat')):
        q='T1' if (z,k)==('C',0) else f'{z}{k+1}'; pl[n+str(k)]=(q,platt(c0['p'][q],c0['st']>k,c0['w']))
for v in D.values():
    v['S']={'frozen':np.cumprod(np.stack([pl[t](v['p'][t]) for t in T],1),1),'inclusive':np.cumprod(np.stack([pl[t](v['p'][t]) for t in I],1),1)}
    for n in('binary','flat'): v['S'][n]=np.stack([pl[n+str(k)][1](v['p'][pl[n+str(k)][0]]) for k in range(3)],1)
TH=dict(PUB); ts=tasks(d)
for k in I+['IA','IU']: r,yy=ts[k]; r,yy=r[c1['ix']],yy[c1['ix']].astype(int); TH[k]=K.optimize_threshold_balanced_accuracy(yy[r],c1['p'][k][r],c1['w'][r])[0]
def wauc(yy,p,wt):
    o=np.argsort(p,kind='mergesort'); yy,p,wt=yy[o].astype(float),p[o],wt[o]; e=np.r_[np.flatnonzero(np.diff(p)),len(p)-1]; cp=np.cumsum(wt*yy)[e]; cn=np.cumsum(wt*(1-yy))[e]; tp=np.diff(np.r_[0,cp]); fn=np.diff(np.r_[0,cn])
    TP=cp[-1]-np.r_[0,cp[:-1]]; FP=cn[-1]-np.r_[0,cn[:-1]]; return np.sum(tp*(np.r_[0,cn[:-1]]+fn/2))/(cp[-1]*cn[-1]),np.sum(tp/cp[-1]*TP/np.maximum(TP+FP,1e-300))
def met(yy,p,f,wt,out,key,pr=None):
    out[key+('auroc',)],out[key+('auprc',)]=wauc(yy,p,wt); out[key+('prev',)]=(wt*yy).sum()/wt.sum()
    if f is not None: tp=(wt*yy*f).sum(); out[key+('sens',)]=tp/(wt*yy).sum(); out[key+('spec',)]=(wt*~yy*~f).sum()/(wt*~yy).sum(); out[key+('ppv',)]=tp/(wt*f).sum() if (wt*f).sum() else np.nan; out[key+('flag',)]=(wt*f).sum()/wt.sum()
    if pr is not None: out[key+('oe',)]=(wt*yy).sum()/(wt*pr).sum(); out[key+('brier',)]=(wt*(pr-yy)**2).sum()/wt.sum()
GR=['planned_attempt','unplanned_attempt','attempt_no_ideation','plan','plan_no_ideation','ideation','none']
def seq(v,names): 
    a=v['p'][names[0]]>=TH[names[0]]; b=a&(v['p'][names[1]]>=TH[names[1]]); return np.stack([a,b,b&(v['p'][names[2]]>=TH[names[2]])],1)
for v in D.values(): v['Q']={'frozen':seq(v,T),'inclusive':seq(v,I)}; v['risk']=tasks(v['x'])
def calc(n,wt):
    v=D[n]; o={}; st,pt,con=v['st'],v['pat'],v['con']
    if n=='YRBSS_attempt_observed':
        for k in v['S']: met(st==3,v['S'][k][:,2],None,wt,o,('population_all',k,'attempt'),v['S'][k][:,2])
        return o
    for j,e in enumerate(('ideation_or_beyond','plan_or_attempt','attempt')):
        yy=st>j
        for k,S in v['S'].items():
            f=v['Q'][k][:,j] if k in v['Q'] else None
            met(yy,S[:,j],f,wt,o,('population_all',k,e),S[:,j])
            met(yy[con],S[con,j],None if f is None else f[con],wt[con],o,('population_consistent',k,e),S[con,j])
    for k in('frozen','inclusive'):     # detection of each response pattern
        for q in GR:
            z=pt==q
            for j in range(3): o['pattern',k,q,f'flag{j+1}']=(wt*z*v['Q'][k][:,j]).sum()/(wt*z).sum()
            if 'attempt' in q: r=z|(st<3); o['pattern',k,q,'auroc_vs_nonattempters']=wauc(z[r],v['S'][k][r,2],wt[r])[0]
    for k in('binary','flat'):
        for q in GR[:3]: z=pt==q; r=z|(st<3); o['pattern',k,q,'auroc_vs_nonattempters']=wauc(z[r],v['S'][k][r,2],wt[r])[0]
    for k in I+['IA','IU']: r,yy=v['risk'][k]; met(yy[r],v['p'][k][r],v['p'][k][r]>=TH[k],wt[r],o,('conditional',k,'redeveloped'))
    for k,t in zip(I,T): r,yy=v['risk'][k]; met(yy[r],v['p'][t][r],v['p'][t][r]>=TH[t],wt[r],o,('conditional',k,'frozen'))
    for k,t in zip(I,T): r=(st>=int(k[1])-1)&con; met((st>=int(k[1]))[r],v['p'][t][r],v['p'][t][r]>=TH[t],wt[r],o,('conditional_consistent',k,'frozen'))
    for a,kk in(('T3','IA'),('T3','IU')): r,yy=v['risk'][kk]; met(yy[r],v['p'][a][r],v['p'][a][r]>=TH[a],wt[r],o,('conditional',kk,'frozen T3'))
    return o
def comp(x,wt):     # composition of the whole input cohort
    pt=pat(x); st=stage(x); o={}; con=(x.sui_pattern_inconsistent==0).to_numpy()
    for q in GR: o['composition','all',q,'pct']=(wt*(pt==q)).sum()/wt.sum(); 
    a=st==3; A=(wt*a).sum()
    for q in GR[:3]: o['composition','attempters',q,'pct']=(wt*(pt==q)).sum()/A
    o['composition','attempters','excluded','pct']=(wt*(a&~con)).sum()/A; o['composition','attempters','no_plan','pct']=(wt*(a&(x.sui_plan.to_numpy(float)==0))).sum()/A
    b=st>=2; o['composition','plan_or_attempt','excluded','pct']=(wt*(b&~con)).sum()/(wt*b).sum(); o['composition','any','excluded','pct']=(wt*((st>0)&~con)).sum()/(wt*(st>0)).sum()
    i=x.sui_ideation.to_numpy(float)==1; np_=i&(x.sui_plan.to_numpy(float)==0); pl_=i&(x.sui_plan.to_numpy(float)==1)
    o['composition','ideators_no_plan','attempt','pct']=(wt*(np_&a)).sum()/(wt*np_).sum(); o['composition','ideators_plan','attempt','pct']=(wt*(pl_&a)).sum()/(wt*pl_).sum()
    o['composition','attempt_prevalence','all','pct']=A/wt.sum(); o['composition','attempt_prevalence','consistent','pct']=(wt*(a&con)).sum()/(wt*con).sum()
    n=lambda c:pd.to_numeric(x[c],errors='coerce').to_numpy(float)
    V={'female':(n('SEX')==2,n('SEX')),'sadness':(n('M_SAD')==2,n('M_SAD')),'stress':(n('M_STR')<=2,n('M_STR')),'lonely':(n('M_LON')>=4,n('M_LON')),'poor_health':(n('PR_HT')>=4,n('PR_HT')),'alcohol':((n('AC_DAYS')>=2)&(n('AC_DAYS')<=7),n('AC_DAYS')),'tobacco':(n('current_tobacco_type')>0,n('current_tobacco_type')),'drug':(n('drug_use_ever')==2,n('drug_use_ever')),'violence':(n('V_TRT')>=2,n('V_TRT'))}
    for q in GR:
        z=pt==q
        for c,(f,r) in V.items(): ok=z&~np.isnan(r); o['profile',c,q,'pct']=(wt*(ok&f)).sum()/(wt*ok).sum() if ok.any() else np.nan
        h=n('sleep_daily_min'); ok=z&~np.isnan(h); o['profile','sleep_min',q,'mean']=(wt*np.where(ok,h,0)).sum()/(wt*ok).sum()
    for c in V:     # unplanned with ideation or no ideation versus planned attempters
        for q in GR[1:3]: o['profile_diff',c,q,'minus_planned']=o['profile',c,q,'pct']-o['profile',c,GR[0],'pct']
    return o
def boot(fn,cl,wt,name,rows):
    pt=pd.Series(fn(wt)); bs=[]
    for z in DZ.replicate(cl,B): bs.append(pd.Series(fn(wt*z)))
    bs=pd.DataFrame(bs)
    for k in pt.index: rows.append((name,*k,pt[k],*np.nanpercentile(bs[k],[2.5,97.5])))
    def df(a,b,lab): rows.append((name,*lab,pt[a]-pt[b],*np.nanpercentile(bs[a]-bs[b],[2.5,97.5])))
    for (an,md,ep,me) in list(pt.index):
        if an=='population_all' and md=='frozen':
            for o in('inclusive','binary','flat'):
                if (an,o,ep,me) in pt.index: df((an,o,ep,me),(an,md,ep,me),('diff_vs_frozen',o,ep,me))
            if ('population_consistent',md,ep,me) in pt.index: df((an,md,ep,me),('population_consistent',md,ep,me),('diff_all_minus_consistent',md,ep,me))
        if an=='conditional' and ep=='redeveloped' and (an,md,'frozen',me) in pt.index: df((an,md,ep,me),(an,md,'frozen',me),('diff_conditional',md,'redeveloped-frozen',me))
rows=[]; nr=[]
for n,x,wt,cl in(('KYRBS',d,w,g),('YRBSS',y[full],wy[full],cy[full])):
    boot(lambda q:comp(x,q),cl,wt,n+'_cohort',rows); nr+=[(n+'_cohort',k,int(v)) for k,v in pd.Series(pat(x)).value_counts().items()]
for n in('KYRBS','YRBSS','YRBSS_attempt_observed'):
    v=D[n]; boot(lambda q:calc(n,q),v['cl'],v['w'],n,rows); nr+=[(n,k,int(c)) for k,c in pd.Series(v['pat']).value_counts().items()]+[(n,'total',len(v['w']))]
    if n!='YRBSS_attempt_observed': nr+=[(n,f'risk_{k}',int(r.sum())) for k,(r,_) in v['risk'].items()]+[(n,f'events_{k}',int(e[r].sum())) for k,(r,e) in v['risk'].items()]
    print(n,'done',flush=True)
pd.DataFrame(rows,columns=['data','analysis','model','group','metric','est','lo','hi']).to_csv(R/'results/inclusive_results.csv',index=False); pd.DataFrame(nr,columns=['data','group','n']).to_csv(R/'results/inclusive_counts.csv',index=False)
json.dump(dict(thr=TH,best={k:M[k]['model'] for k in I+['IA','IU']},val={k:{a:b['val'] for a,b in M[k]['search'].items()} for k in I+['IA','IU']}),open(R/'results/inclusive_meta.json','w'),indent=1,default=float)
