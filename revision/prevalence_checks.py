"""Differences in outcome proportions between surveys, and local development as an alternative to transport (Reviewer 1, comment 19).
1 Proportions under alternative definitions, years, and subgroups; limits for missing plan answers in YRBSS.
2 Standardization with the 21 comparable predictors: the part of the difference related to measured characteristics, with the Korean or the United States associations. The rest is unexplained and can reflect measurement, culture, unmeasured risk, or nonresponse.
3 Models developed in YRBSS with five fold cross fitting by primary sampling unit (five repeats) compared with the transported Korean models before and after recalibration.
Usage: prevalence_checks.py <raw data folder> <B>; refit_sets.py must be run first"""
from candidate_checks import *
from joblib import Parallel,delayed
B=int(sys.argv[2]); ex=lambda x:1/(1+np.exp(-x)); ci=lambda v:(v[0],*np.nanpercentile(v[1:],[2.5,97.5]))
def irl(Z,y,w,lam=1.,b=None):
    b=np.zeros(Z.shape[1]) if b is None else b.copy(); Lm=np.r_[0,np.full(Z.shape[1]-1,lam)]
    for _ in range(40):
        p=ex(np.clip(Z@b,-30,30)); g=Z.T@(w*(y-p))-Lm*b; h=(Z*(w*p*(1-p))[:,None]).T@Z+np.diag(Lm); u=np.linalg.solve(h+1e-9*np.eye(len(b)),g); b+=u
        if np.abs(u).max()<1e-6: break
    return b
def std(ZK,yk,wk,ZY,yy,wy,bk,by):
    bk,by=irl(ZK,yk,wk,b=bk),irl(ZY,yy,wy,b=by); mk,my=np.average(yk,weights=wk),np.average(yy,weights=wy); cy=np.average(ex(ZY@bk),weights=wy); ck=np.average(ex(ZK@by),weights=wk)
    return (mk,my,my-mk,cy,cy-mk,my-cy,ck,my-ck,ck-mk),bk,by
def chunk(ZK,yk,wk,RK,ZY,yy,wy,RY,bk,by): return [std(ZK,yk,wk*a,ZY,yy,wy*b,bk,by)[0] for a,b in zip(RK,RY)]
SN=['KYRBS','YRBSS','difference','YRBSS characteristics with KYRBS associations','related to characteristics (KYRBS associations)','unexplained (KYRBS associations)','KYRBS characteristics with YRBSS associations','related to characteristics (YRBSS associations)','unexplained (YRBSS associations)']
def m3(e,p,w): a,b,_=wauc(e,p,w); pr=np.average(e,weights=w); return a,b-pr,1-np.average((p-e)**2,weights=w)/(pr*(1-pr))
def m3s(e,P,W): return [[np.mean([m3(e,p,w) for p in v],0) for v in P] for w in W]
if __name__=='__main__':
    d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); y0=H.match(load_yrbss(),H.raw(R),'lower'); L=LL['21']; rows=[]
    # 1 proportions
    bad=(d.sui_pattern_inconsistent==1).to_numpy(); yr=d.YEAR.astype(int).to_numpy(); RK=list(DZ.replicate(ck,B,5)); RY=list(DZ.replicate(DZ.ylab(y0),B,6)); w0=K.normalized_weight(y0.W)
    def pro(lab,ds,num,den,wt,R_): num,den=np.asarray(num,float),np.asarray(den,bool); v=np.array([(wt*num*den).sum()/(wt*den).sum()]+[(wt*r*num*den).sum()/(wt*r*den).sum() for r in R_]); rows.append((lab,ds,int(den.sum()),*ci(100*v)))
    g=lambda c,x:pd.to_numeric(x[c],errors='coerce').to_numpy(float); kc,kp,ka=(g(c,d)==1 for c in('sui_ideation','sui_plan','sui_attempt')); c_,p_,a_=(g(c,y0) for c in('sui_ideation','sui_plan','sui_attempt')); bi=(y0.sui_pattern_inconsistent==0).to_numpy()
    pro('plan among ideators, primary','KYRBS',kp,kc&~bad,w,RK); pro('plan among ideators, primary','YRBSS',p_==1,(c_==1)&bi,w0,RY)
    pro('plan among ideators, all response patterns','KYRBS',kp,kc,w,RK); pro('plan among ideators, all response patterns','YRBSS',p_==1,(c_==1)&~np.isnan(p_),w0,RY)
    pro('plan among ideators, missing plan counted as no','YRBSS',p_==1,c_==1,w0,RY); pro('plan among ideators, missing plan counted as yes','YRBSS',(p_==1)|np.isnan(p_),c_==1,w0,RY)
    for z in sorted(set(yr)): pro(f'plan among ideators, {z}','KYRBS',kp,kc&~bad&(yr==z),w,RK)
    for c,nm in(('SEX','sex'),('GRADE','grade')):
        for v in sorted(pd.to_numeric(d[c],errors='coerce').dropna().unique()):
            pro(f'plan among ideators, {nm} {int(v)}','KYRBS',kp,kc&~bad&(g(c,d)==v),w,RK)
            if c in y0: pro(f'plan among ideators, {nm} {int(v)}','YRBSS',p_==1,(c_==1)&bi&(g(c,y0)==v),w0,RY)
    for lab,u,v in(('ideation, all respondents',kc,c_),('plan, all respondents',kp,p_),('attempt, all respondents',ka,a_)): pro(lab,'KYRBS',u,np.ones(len(d),bool),w,RK); pro(lab,'YRBSS',v==1,~np.isnan(v),w0,RY)
    print('plan missing among YRBSS ideators',int((np.isnan(p_)&(c_==1)).sum()),'of',int((c_==1).sum())); o=pd.DataFrame(rows,columns='measure data n est lo hi'.split()); o.to_csv(R/'results/prevalence_definitions.csv',index=False); print(o.round(1).to_string(),flush=True)
    # 2 standardization and 3 local development
    al=np.flatnonzero(~bad); SK=S[al]; cK=ck[al]; R1=list(DZ.replicate(cK,B,5)); R2=list(DZ.replicate(cy,B,6)); Q=np.load(R/'results/predictor_set_scores.npz'); out=[]; loc=[]; G=np.load(OC/'frame.npz',allow_pickle=True); ti=np.concatenate([s['train'],s['tuning_validation']])
    for j,t in enumerate(T):
        p=HP['21'][f'{NM[t]}__{LR}']; r,q=SK>=j,sy>=j; pre=make(LR,p,L).steps[0][1]; pre.fit(XK.iloc[al[r]][L]); D=lambda X:np.c_[np.ones(len(X)),(lambda z:z.toarray() if hasattr(z,'toarray') else np.asarray(z))(pre.transform(X[L]))].astype(float)
        ZK,ZY=D(XK.iloc[al[r]]),D(XY[q]); keep=np.r_[True,(ZK[:,1:].std(0)>0)]; ZK,ZY=ZK[:,keep],ZY[:,keep]; yk,yy=(SK[r]>j).astype(float),(sy[q]>j).astype(float); v,bk,by=std(ZK,yk,w[al[r]],ZY,yy,wy[q],None,None)
        V=np.array([v]+[x for c in Parallel(n_jobs=8,max_nbytes='1M')(delayed(chunk)(ZK,yk,w[al[r]],[a[r] for a in R1[i::32]],ZY,yy,wy[q],[a[q] for a in R2[i::32]],bk,by) for i in range(32)) for x in c]); out+=[(t,n,*ci(100*V[:,i])) for i,n in enumerate(SN)]; print(t,V[0].round(3),flush=True)
        wq,cq=wy[q],cy[q]; XQ=XY[q]; P={n:[] for n in('Korean model','Korean model, recalibrated in YRBSS','Local logistic regression','Local LightGBM')}; pk=Q[f'21|{t}|YRBSS matched']; pl=HP['21'][f'{NM[t]}__lightgbm']; un=np.unique(cq)
        for rep in range(5):
            u=np.random.default_rng(100+rep).permutation(un); fo=dict(zip(u,np.arange(len(u))%5)); fo=np.array([fo[c] for c in cq]); a,b,c=np.zeros(len(yy)),np.zeros(len(yy)),np.zeros(len(yy))
            for f in range(5):
                i,z=fo!=f,fo==f; a[z]=platt(pk[i],yy[i].astype(int),wq[i])(pk[z]); sl=[x for x in L if XQ[i][x].notna().any()]
                for alg,tg in((LR,b),('lightgbm',c)): pp={**(p if alg==LR else pl),'class_balance':'none'}; M=make(alg,pp,sl); M.fit(XQ[i][sl],yy[i].astype(int),model__sample_weight=wq[i]/wq[i].mean()); tg[z]=M.predict_proba(XQ[z][sl])[:,1]
            for n,x in zip(P,(pk,a,b,c)): P[n].append(x)
        P['Korean model']=P['Korean model'][:1]; W=[wq]+[wq*z[q] for z in R2]; E=np.array([x for c in Parallel(n_jobs=10)(delayed(m3s)(yy,list(P.values()),W[i:i+84]) for i in range(0,len(W),84)) for x in c])
        for i,me in enumerate(('auroc','auprc_gain','skill')):
            for n,a in enumerate(P): loc.append((t,a,'value',me,*ci(E[:,n,i]))); n and loc.append((t,a,'minus Korean model',me,*ci(E[:,n,i]-E[:,0,i]))); n>1 and loc.append((t,a,'minus recalibrated Korean model',me,*ci(E[:,n,i]-E[:,1,i])))
    o=pd.DataFrame(out,columns='stage quantity est lo hi'.split()); o.to_csv(R/'results/prevalence_standardization.csv',index=False); print(o.round(1).to_string()); o=pd.DataFrame(loc,columns='stage model quantity metric est lo hi'.split()); o.to_csv(R/'results/local_development.csv',index=False); print(o.round(4).to_string())
