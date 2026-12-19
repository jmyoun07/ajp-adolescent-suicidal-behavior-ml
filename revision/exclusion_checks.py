"""Excluded participants in KYRBS and YRBSS (Reviewer 1, comment 10).
1 flow: reasons for exclusion, with the plan item that was blank for every respondent of a sampling cluster separated from single unanswered items.
2 characteristics of included and excluded groups, weighted, with standardized mean differences (SMD) from the included group.
3 external and internal performance of the frozen models (21 and 40 predictors) after (a) adding every respondent with an observed ideation answer to T1,
  (b) inverse probability of inclusion weighting, (c) multiple imputation of incomplete suicide responses (20 imputations from a multinomial model of the
  eight response patterns, restricted to patterns compatible with the answers given). Paired cluster bootstrap. Usage: exclusion_checks.py <B>"""
import joblib
from common import *
import design as DZ
import match_yrbss as H
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
B=int(sys.argv[1]); SUI=['sui_ideation','sui_plan','sui_attempt']; PAT=[(0,0,0),(1,0,0),(1,1,0),(1,1,1),(0,1,0),(0,0,1),(0,1,1),(1,0,1)]   # first four are retained
d,w,m,s=load_kyrbs(); q=H.raw(R); y=H.match(load_yrbss(),q,'lower')
d['cl']=d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str); y['cl']=y.CLUSTER.astype(str); d['unit']=d.cl; y['unit']=DZ.ylab(y); d['w']=w; y['w']=K.normalized_weight(y.W); y['race']=pd.to_numeric(q.raceeth,errors='coerce').to_numpy()
num=lambda x,c:pd.to_numeric(x[c],errors='coerce') if c in x else pd.Series(np.nan,index=x.index)
blank=y.groupby('cl').sui_plan.transform(lambda t:t.isna().all()).astype(bool)
for x in(d,y):
    a=x[SUI].apply(pd.to_numeric,errors='coerce'); x['g']=np.where(a.isna().any(axis=1),'incomplete',np.where(pd.to_numeric(x.sui_pattern_inconsistent)==1,'inconsistent','included'))
y['g2']=np.where((y.g=='incomplete')&blank,'plan item blank in cluster',np.where(y.g=='incomplete','unanswered item',y.g))
fl=[]
for ds,x in(('KYRBS',d),('YRBSS',y)):
    W=x.w.sum()
    for k,v in x.groupby('g2' if ds=='YRBSS' else 'g'): fl.append((ds,k,len(v),100*len(v)/len(x),100*v.w.sum()/W,v.cl.nunique()))
u=y[y.g=='incomplete']; pat=u[SUI].isna().astype(int).apply(lambda r:''.join(map(str,r)),axis=1).value_counts()
for k,v in pat.items(): fl.append(('YRBSS','missing '+k,int(v),100*v/len(y),np.nan,np.nan))
for c in SUI: v=u[c].dropna(); fl.append(('YRBSS','observed '+c+' in incomplete',len(v),100*np.average(v,weights=u.w[v.index]),100*v.mean(),np.nan))
i_,a_=num(y,SUI[0]),num(y,SUI[2]); fl.append(('YRBSS','ideation observed, all',int(i_.notna().sum()),100*np.average(i_.dropna(),weights=y.w[i_.notna()]),np.nan,np.nan))
fl=pd.DataFrame(fl,columns=['data','group','n','pct','pct_weighted','clusters']); fl.to_csv(R/'results/exclusion_flow.csv',index=False); print(fl.round(2).to_string())
# 2 characteristics
CH={'Female sex':('SEX',lambda z:z==2),'Grade 9 or KYRBS grade 3':('GRADE',lambda z:z==3),'Grade 12 or KYRBS grade 6':('GRADE',lambda z:z==6),'Age, years':('AGE_M',lambda z:z/12),
'White':('race',lambda z:z==5),'Black':('race',lambda z:z==3),'Hispanic or Latino':('race',lambda z:z.isin([6,7])),'Asian':('race',lambda z:z==2),'Depressive sadness':('M_SAD',lambda z:z==2),'Frequent loneliness or poor mental health':('M_LON',lambda z:z>=4),'High stress':('M_STR',lambda z:z<=2),
'Low school record':('E_S_RCRD',lambda z:z>=4),'Alcohol use in the past 30 days':('AC_DAYS',lambda z:(z>=2)&(z<=7)),'Current tobacco use':('current_tobacco_type',lambda z:z>=1),'Ever drug use':('drug_use_ever',lambda z:z==2),'Violence related treatment or fight':('V_TRT',lambda z:z>=2),'Sleep, minutes per day':('sleep_daily_min',lambda z:z),
'Suicidal ideation':('sui_ideation',lambda z:z==1),'Suicide plan':('sui_plan',lambda z:z==1),'Suicide attempt':('sui_attempt',lambda z:z==1)}
P21=pd.read_csv(R.parent/'repo21/metadata/kyrbs2020_2024_40predictor_list.csv',encoding='utf-8-sig').predictor.tolist()
av=[p for p in P21 if not y.loc[blank,p].isna().mean()>.99]
row=[]
for ds,x in(('KYRBS',d),('YRBSS',y)):
    gs=['included','inconsistent']+(['plan item blank in cluster','unanswered item','incomplete','any excluded'] if ds=='YRBSS' else [])
    f_=lambda g:(x.g!='included') if g=='any excluded' else ((x.g2==g) if ds=='YRBSS' and g!='incomplete' else x.g==g)
    for nm,(c,f) in CH.items():
        z=num(x,c); ok=z.notna(); e=f(z).astype(float); r0=None
        for g in gs:
            k=f_(g)&ok; n=int(k.sum()); mis=100*(1-n/f_(g).sum())
            if n==0: row.append((ds,nm,g,0,mis,np.nan,np.nan,np.nan)); continue
            mu=np.average(e[k],weights=x.w[k]); va=np.average((e[k]-mu)**2,weights=x.w[k]); r0=r0 or (mu,va); row.append((ds,nm,g,n,mis,mu,np.sqrt(va),(mu-r0[0])/np.sqrt((va+r0[1])/2)))
    if ds=='YRBSS':
        mm=y[P21].isna().mean(axis=1)*len(P21)
        for g in gs: k=f_(g); row.append((ds,'Missing predictors of 21',g,int(k.sum()),0,np.average(mm[k],weights=y.w[k]),np.nan,np.nan))
ch=pd.DataFrame(row,columns=['data','characteristic','group','n_observed','pct_missing','value','sd','smd']); ch.to_csv(R/'results/exclusion_characteristics.csv',index=False)
print(ch.pivot_table(index=['data','characteristic'],columns='group',values='value',sort=False).round(3).to_string()); print(ch.pivot_table(index=['data','characteristic'],columns='group',values='smd',sort=False).round(2).to_string()); print('max missing',ch[ch.group=='included'][['data','characteristic','pct_missing']].round(1).to_string())
# 3 performance
M={'21':joblib.load(R.parent/'repo21/results/staged_primary.joblib'),'40':joblib.load(R/'results/staged_primary.joblib')}; XK,XY=(K.clean_x_for_model(x[PREDS]) for x in(d,y)); T=['T1','T2','T3']
PR={(k,ds):np.stack([M[k][t]['pipe'].predict_proba(X[M[k][t]['sel']])[:,1] for t in T],1) for k in M for ds,X in(('KYRBS',XK),('YRBSS',XY))}
def wauc(y,p,wt):
    o=np.argsort(p,kind='mergesort'); y,p,wt=y[o],p[o],wt[o]; e=np.r_[np.flatnonzero(np.diff(p)),len(p)-1]; cp=np.cumsum(wt*y)[e]; cn=np.cumsum(wt*(1-y))[e]; tp=np.diff(np.r_[0,cp]); fn=np.diff(np.r_[0,cn])
    TP=cp[-1]-np.r_[0,cp[:-1]]; FP=cn[-1]-np.r_[0,cn[:-1]]; return np.sum(tp*(np.r_[0,cn[:-1]]+fn/2))/(cp[-1]*cn[-1]),np.sum(tp/cp[-1]*TP/np.maximum(TP+FP,1e-300))
def met(e,p,wt,th): f=p>=th; a,b=wauc(e,p,wt); return np.array([a,b,(wt*e*f).sum()/(wt*e).sum(),(wt*(1-e)*~f).sum()/(wt*(1-e)).sum(),(wt*e).sum()/wt.sum()])
ME=['auroc','auprc','sens','spec','prev']
def design(x,race):
    c={'SEX':num(x,'SEX'),'GRADE':num(x,'GRADE'),'M_SAD':num(x,'M_SAD'),'AC':CH['Alcohol use in the past 30 days'][1](num(x,'AC_DAYS')).where(num(x,'AC_DAYS').notna()),'TB':(num(x,'current_tobacco_type')>=1).where(num(x,'current_tobacco_type').notna()),'DR':num(x,'drug_use_ever'),'PA':num(x,'PA_TOT'),'AGE':(num(x,'AGE_M')//12)}
    if race: c['RACE']=x.race
    return pd.get_dummies(pd.DataFrame(c).astype(float).fillna(-1).astype(int).astype(str),drop_first=True).astype(float)
rng=np.random.default_rng(10); out=[]; info=[]
for ds,x,ix in(('KYRBS',d,None),('YRBSS',y,np.arange(len(y)))):
    Z=design(x,ds=='YRBSS').to_numpy(); inc=(x.g=='included').to_numpy(); W=x.w.to_numpy()
    e=LogisticRegression(C=np.inf,max_iter=3000).fit(Z,inc,sample_weight=W).predict_proba(Z)[:,1]; iw=1/e; cap=np.quantile(iw[inc],.99); iw=np.minimum(iw,cap); info.append((ds,'inclusion model AUROC',wauc(inc.astype(float),e,W)[0]))
    ww=lambda v:v.sum()**2/(v**2).sum(); info+= [(ds,'effective n, survey weights',ww(W[inc])),(ds,'effective n, inclusion weights',ww((W*iw)[inc]))]
    # balance after weighting
    al=np.ones(len(x),bool); bal=[]
    for j in range(Z.shape[1]):
        mu=np.average(Z[:,j],weights=W); sd=np.sqrt(max(mu*(1-mu),1e-9)); bal.append((abs(np.average(Z[inc,j],weights=W[inc])-mu)/sd,abs(np.average(Z[inc,j],weights=(W*iw)[inc])-mu)/sd))
    info+=[(ds,'largest SMD included vs all, before',max(b[0] for b in bal)),(ds,'largest SMD included vs all, after',max(b[1] for b in bal))]
    if ds=='KYRBS':
        tc=set(d.cl.iloc[s['test']]); ix=np.flatnonzero(d.cl.isin(tc))
    A=x[SUI].apply(pd.to_numeric,errors='coerce').to_numpy(float)[ix]; inc=inc[ix]; W=W[ix]; iw=iw[ix]; st=np.where(inc,np.nansum(A,1),-1); cl,uq=pd.factorize(x.cl.to_numpy()[ix]); g2=(x.g2 if ds=='YRBSS' else x.g).to_numpy()[ix]
    mult=np.stack([np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq)) for _ in range(B)]).astype(float)[:,cl]   # keeps the random sequence of the imputations
    mult=np.stack(list(DZ.replicate(x.unit.to_numpy(str)[ix],B,10)))
    if ds=='YRBSS':     # imputations are shared by both predictor sets; the scores of the 21 predictor models enter the imputation model
        cmp_=~np.isnan(A).any(1); lab=np.full(len(A),-1)
        for j,pt in enumerate(PAT): lab[cmp_&(A==pt).all(1)]=j
        G=np.c_[Z,logit(np.clip(PR['21',ds],1e-6,1-1e-6)),CH['Frequent loneliness or poor mental health'][1](num(y,'M_LON')),num(y,'M_LON').isna()]; G=StandardScaler().fit_transform(G); NI=20; IMP=[]; inco=np.flatnonzero(~cmp_)
        comp=np.array([[all(np.isnan(A[r,c]) or A[r,c]==pt[c] for c in range(3)) for pt in PAT] for r in inco])
        for b in range(NI):
            bw=np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq))[cl]; f=cmp_&(bw>0); lm=LogisticRegression(C=1,max_iter=2000).fit(G[f],lab[f],sample_weight=bw[f]); pp=np.zeros((len(inco),8)); pp[:,lm.classes_]=lm.predict_proba(G[inco]); pp*=comp; pp/=pp.sum(1,keepdims=True)
            z=lab.copy(); z[inco]=(pp.cumsum(1)<rng.random((len(inco),1))).sum(1).clip(0,7); IMP.append(np.where(z<4,z,-1)); info.append((ds,f'imputation {b+1}: hierarchy inconsistent %',100*np.average(z>=4,weights=W)))
            for k_,v_ in(('retained',(z[inco]<4).sum()),): info.append((ds,f'imputation {b+1}: {k_} among incomplete',v_))
    for k in M:
        P=PR[k,ds][ix]
        for j,t in enumerate(T):
            th=float(M[k][t]['thr_stored']); r=st>=j; e=(st>j).astype(float); base=met(e[r],P[r,j],W[r],th); bb=np.array([met(e[r],P[r,j],(W*z)[r],th) for z in mult])
            def add(a,pt,bs,n,ev):
                for i,me in enumerate(ME): out.append((ds,k,t,a,me,pt[i],*np.nanpercentile(bs[:,i],[2.5,97.5]),pt[i]-base[i],*np.nanpercentile(bs[:,i]-bb[:,i],[2.5,97.5]),n,ev))
            add('primary',base,bb,int(r.sum()),int(e[r].sum())); v=W*iw; add('inclusion weighted',met(e[r],P[r,j],v[r],th),np.array([met(e[r],P[r,j],(v*z)[r],th) for z in mult]),int(r.sum()),int(e[r].sum()))
            if j==0:
                o=~np.isnan(A[:,0]); e0=np.nan_to_num(A[:,0]); add('all with observed ideation',met(e0[o],P[o,0],W[o],th),np.array([met(e0[o],P[o,0],(W*z)[o],th) for z in mult]),int(o.sum()),int(e0[o].sum()))
                for gg in sorted(set(g2)-{'included'}):
                    o=(~np.isnan(A[:,0]))&(g2==gg)
                    if gg=='plan item blank in cluster' : bs=np.full((B,5),np.nan)      # two large clusters only, no cluster bootstrap
                    else: bs=np.array([met(e0[o],P[o,0],(W*z)[o],th) for z in mult])
                    pt=met(e0[o],P[o,0],W[o],th)
                    for i,me in enumerate(ME): out.append((ds,k,t,'only '+gg,me,pt[i],*(np.nanpercentile(bs[:,i],[2.5,97.5]) if np.isfinite(bs).any() else (np.nan,np.nan)),np.nan,np.nan,np.nan,int(o.sum()),int(e0[o].sum())))
            if ds=='YRBSS':
                pts=[];bs=[];df=[];nn=[]
                for b,z in enumerate(IMP):
                    r2=z>=j; e2=(z>j).astype(float); pts.append(met(e2[r2],P[r2,j],W[r2],th)); nn.append((r2.sum(),e2[r2].sum()))
                    for c in range(b,B,NI): bs.append(met(e2[r2],P[r2,j],(W*mult[c])[r2],th)); df.append(bs[-1]-bb[c])
                pt=np.mean(pts,0); bs,df=np.array(bs),np.array(df); n_,e_=np.mean(nn,0)
                for i,me in enumerate(ME): out.append((ds,k,t,'imputed',me,pt[i],*np.percentile(bs[:,i],[2.5,97.5]),pt[i]-base[i],*np.percentile(df[:,i],[2.5,97.5]),int(round(n_)),int(round(e_))))
o=pd.DataFrame(out,columns='data set stage analysis metric est lo hi diff diff_lo diff_hi n events'.split()); o.to_csv(R/'results/exclusion_performance.csv',index=False); pd.DataFrame(info,columns=['data','item','value']).to_csv(R/'results/exclusion_weighting.csv',index=False)
print(pd.DataFrame(info).round(3).to_string())
for me in('auroc','auprc','sens','spec','prev'): print(me); print(o[o.metric==me].drop(columns='metric').round(3).to_string())
