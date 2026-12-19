"""Differences between Korean and United States adolescents and their relation to external performance (Reviewer 2, comment 3). 21 predictor models.
profile  prevalence of each comparable predictor by stage, and odds ratios adjusted for sex and grade in each survey with the ratio of odds ratios
mix      KYRBS test data weighted to the predictor proportions of YRBSS (entropy balancing): part of the change in performance related to predictor distributions
items    YRBSS items without a KYRBS counterpart: odds ratios, and discrimination of models within YRBSS with and without these items
extra    sexual intercourse (not a predictor) in both surveys, and the main cause of stress in KYRBS 2020
recal    YRBSS performance after updates estimated in small samples from one half of the primary sampling units and evaluated in the other half
Usage: country_checks.py <raw data folder> <B> <profile|mix|items|extra|recal>; refit_sets.py must be run first"""
from candidate_checks import *
from joblib import Parallel,delayed
from class_balance_checks import irls,lg as lgt
B=int(sys.argv[2]); ci=lambda v:(v[0],*np.nanpercentile(v[1:],[2.5,97.5])); ex=lambda x:1/(1+np.exp(-x))
V={'Female sex':('SEX',lambda x:x==2),'Low school record':('E_S_RCRD',lambda x:x>=4),'Perceived overweight':('PR_BI',lambda x:x>=4),'Overweight or obesity':('adolescent_bmi_category',lambda x:x>=3),'Attempted weight loss':('WC_MN',lambda x:x==2),'Depressive sadness':('M_SAD',lambda x:x==2),'Sleep below 6 hours':('sleep_daily_min',lambda x:x<360),
'Alcohol use, past 30 days':('AC_DAYS',lambda x:(x>=2)&(x<=7)),'Drunkenness or binge drinking, past 30 days':('AC_DRUNK',lambda x:(x>=2)&(x<=4)),'Current tobacco or vaping product use':('current_tobacco_type',lambda x:x>=1),'Current cigarette smoking':('TC_AMNT',lambda x:x<9999),'Ever drug use':('drug_use_ever',lambda x:x==2),
'Physical activity on 5 or more days':('PA_TOT',lambda x:x>=6),'Muscle strengthening on 3 or more days':('PA_MSC',lambda x:x>=4),'No breakfast on any day':('F_BR',lambda x:x==1),'Daily fruit intake':('F_FRUIT',lambda x:x>=5),'Daily sweet drink intake':('sweet_drink_freq',lambda x:x>=5),'Water intake below 3 cups':('F_WAT',lambda x:x<=2)}
def wl(X,y,w,it=25):      # weighted logistic regression on grouped data; w: patterns x 2
    b=np.zeros(X.shape[1]); n=w.sum(1)
    for _ in range(it):
        p=ex(X@b); g=X.T@(w[:,1]-n*p)-1e-6*b; u=np.linalg.solve((X*(n*p*(1-p))[:,None]).T@X+1e-6*np.eye(len(b)),g); b+=np.clip(u,-3,3)
        if np.abs(u).max()<1e-7: break
    return b
def ors(z,out,sex,gr,wt,cl,M,adj=True):   # log odds ratio for estimate and replicates
    ok=~(np.isnan(z)|np.isnan(sex)|np.isnan(gr)); c,u=pd.factorize(pd.Series(list(zip(z[ok],sex[ok],gr[ok])))); u=np.array([list(x) for x in u],float); k=len(u); A=np.zeros((M.shape[1],k*2)); np.add.at(A,(cl[ok],c*2+out[ok].astype(int)),wt[ok]); X=np.c_[np.ones(k),u[:,0]]
    if adj: X=np.c_[X,u[:,1]==2,*[u[:,2]==g for g in np.unique(u[:,2])[1:]]]
    X=X.astype(float); return np.array([wl(X,None,v.reshape(k,2))[1] for v in M@A])
def units(cl,seed,nm=None): u,ix=np.unique(np.asarray(cl,dtype=str),return_inverse=True); return ix,np.r_[np.ones((1,len(u))),np.stack(list(DZ.replicate(u,B,seed)))]
if __name__=='__main__':
    mode=sys.argv[3]; d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); rq=H.raw(R); y0=H.match(load_yrbss(),rq,'lower'); inc=np.flatnonzero((y0.sui_pattern_inconsistent==0).to_numpy()); y1=y0.iloc[inc]; num=lambda x,c:pd.to_numeric(x[c],errors='coerce').to_numpy(float)
    ok=np.flatnonzero((d.sui_pattern_inconsistent!=1).to_numpy()); dk=d.iloc[ok]; D={'KYRBS':(dk,S[ok],w[ok],*units(ck[ok],21)),'YRBSS':(y1,sy,wy,*units(cy,22))}
    if mode=='profile':
        rows=[]
        for nm,(c,f) in V.items():
            Z={}
            for ds,(x,st,wt,ix,M) in D.items(): a=num(x,c); Z[ds]=np.where(np.isnan(a),np.nan,f(a))
            for j,t in enumerate(T):
                pv={};o={}
                for ds,(x,st,wt,ix,M) in D.items():
                    r=(st>=j)&~np.isnan(Z[ds]); n_=M.shape[1]; a=np.bincount(ix[r],wt[r]*Z[ds][r],n_); b=np.bincount(ix[r],wt[r],n_); pv[ds]=(M@a)/(M@b); rows.append((nm,t,ds,'prevalence',*ci(100*pv[ds])))
                    r=st>=j; sx=np.full(len(st),2.) if c=='SEX' else num(x,'SEX'); o[ds]=ors(Z[ds][r],(st[r]>j),sx[r],num(x,'GRADE')[r],wt[r],ix[r],M); rows.append((nm,t,ds,'odds ratio',*ci(np.exp(o[ds]))))
                rows.append((nm,t,'YRBSS minus KYRBS','prevalence',*ci(100*(pv['YRBSS']-pv['KYRBS'])))); p1,p2=pv['YRBSS'][0],pv['KYRBS'][0]; rows.append((nm,t,'YRBSS minus KYRBS','standardized difference',(p1-p2)/np.sqrt((p1*(1-p1)+p2*(1-p2))/2),np.nan,np.nan)); rows.append((nm,t,'YRBSS to KYRBS','ratio of odds ratios',*ci(np.exp(o['YRBSS']-o['KYRBS']))))
        z=pd.DataFrame(rows,columns='predictor stage data quantity est lo hi'.split()); z.to_csv(R/'results/country_profile.csv',index=False)
        z['x']=[f'{a:.2f}({b:.2f},{c:.2f})' for a,b,c in zip(z.est,z.lo,z.hi)]; print(z.pivot_table(index=['stage','predictor'],columns=['quantity','data'],values='x',aggfunc='first',sort=False).to_string())
    if mode=='mix':
        te=s['test']; Q=np.load(R/'results/predictor_set_scores.npz')
        G={'Sex and grade':['Female sex','Grade 4','Grade 5','Grade 6'],'Depressive sadness':['Depressive sadness'],'Alcohol, tobacco, and drug use':list(V)[7:12]}; G['School, sleep, weight, activity, and diet']=[v for v in V if v not in sum(G.values(),[])]; G['All characteristics']=sum(G.values(),[])
        def ind(x): z=pd.DataFrame({n:(lambda a:np.where(np.isnan(a),np.nan,f(a)))(num(x,c)) for n,(c,f) in V.items()}); return z.assign(**{f'Grade {g}':np.where(np.isnan(num(x,'GRADE')),np.nan,num(x,'GRADE')==g) for g in(4,5,6)})
        def ebal(X,wt,tg,b=None):     # entropy balancing: weighted means of X equal tg
            Z=X-tg; b=np.zeros(Z.shape[1]) if b is None else b.copy(); ob=lambda b:np.log((wt*np.exp(np.clip(Z@b,-50,50))).sum())
            for _ in range(80):
                u=wt*np.exp(np.clip(Z@b,-50,50)); u/=u.sum(); g=Z.T@u; H_=(Z*u[:,None]).T@Z-np.outer(g,g)+1e-9*np.eye(len(b)); st=np.linalg.solve(H_,g); k=1.; o0=ob(b)
                while ob(b-k*st)>o0+1e-12 and k>1e-4: k/=2
                b=b-k*st
                if np.abs(g).max()<1e-7: break
            if np.abs(g).max()>1e-4: return None,b     # targets outside the range of the resample
            return np.exp(np.clip(Z@b,-50,50)),b
        ME=['auroc','spec','sens','flag','mean_pred','event','oe','intercept']; rows=[]; bal=[]
        def met(e,p,wt,h):
            a=wauc(e,p,wt)[0]; f=p>=h; W=wt.sum(); r=(wt*e).sum()/W; mp=(wt*p).sum()/W; return a,(wt*(1-e)*~f).sum()/(wt*(1-e)).sum(),(wt*e*f).sum()/(wt*e).sum(),(wt*f).sum()/W,mp,r,r/mp,irls(np.ones((len(e),1)),e,wt,lgt(p))[0]
        for j,t in enumerate(T):
            rk=np.flatnonzero(S[te]>=j); rk=te[rk]; qy=np.flatnonzero(sy>=j); ek,ey=(S[rk]>j).astype(float),(sy[qy]>j).astype(float); pk,py=Q[f'21|{t}|KYRBS'],Q[f'21|{t}|YRBSS matched']; h=float(BM['21'].calibration_threshold[t]); zk,zy=ind(d.iloc[rk]),ind(y1.iloc[qy]); zk=zk.fillna(zk.mean()); MY=zy.notna().to_numpy(float); VY=zy.fillna(0).to_numpy(float); nm_=list(zk.columns); XX=zk.to_numpy(float); ii={n:[nm_.index(v) for v in c] for n,c in G.items()}
            wk_,wy_=w[rk]/w[rk].mean(),wy[qy]/wy[qy].mean(); tgt=lambda b:((wy_*b)@VY)/((wy_*b)@MY); st0={n:ebal(XX[:,c],wk_,tgt(np.ones(len(qy)))[c]) for n,c in ii.items()}
            for n,c in ii.items():
                u=wk_*st0[n][0]; assert np.abs((u@XX[:,c])/u.sum()-tgt(np.ones(len(qy)))[c]).max()<1e-4,(t,n)
                for i_,v in enumerate(nm_): bal.append((t,n,v,100*np.average(XX[:,i_],weights=wk_),100*np.average(XX[:,i_],weights=u),100*tgt(np.ones(len(qy)))[i_],u.sum()**2/(u**2).sum(),len(rk)))
            def one(i,a,b): tb=tgt(b); return [met(ek,pk,wk_*a,h)]+[(lambda g:[np.nan]*8 if g is None else met(ek,pk,wk_*a*g,h))(ebal(XX[:,c],wk_*a,tb[c],st0[n][1])[0]) for n,c in ii.items()]+[met(ey,py,wy_*b,h)]
            E=np.array(Parallel(n_jobs=10)(delayed(one)(i,a,b) for i,(a,b) in enumerate(zip([np.ones(len(rk))]+[x[S[te]>=j] for x in DZ.replicate(ck[te],B,1)],[np.ones(len(qy))]+[x[qy] for x in DZ.replicate(cy,B,2)])))); N=['unweighted',*ii,'YRBSS']; print(t,'resamples without a solution',dict(zip(N,np.isnan(E[:,:,0]).sum(0))),flush=True)
            for i,me in enumerate(ME):
                for k,n in enumerate(N): rows.append((t,n,'value',me,*ci(E[:,k,i])))
                rows.append((t,'YRBSS','total change',me,*ci(E[:,-1,i]-E[:,0,i])))
                for k,n in enumerate(N[1:-1],1): rows.append((t,n,'related to distribution',me,*ci(E[:,k,i]-E[:,0,i]))); rows.append((t,n,'remaining',me,*ci(E[:,-1,i]-E[:,k,i])))
        z=pd.DataFrame(rows,columns='stage weighting quantity metric est lo hi'.split()); z.to_csv(R/'results/country_mix.csv',index=False); b=pd.DataFrame(bal,columns='stage weighting predictor KYRBS weighted YRBSS ess n'.split()); b.to_csv(R/'results/country_mix_balance.csv',index=False)
        z['x']=[f'{a:.3f}({c:.3f},{e:.3f})' for a,c,e in zip(z.est,z.lo,z.hi)]; print(z.pivot_table(index=['stage','weighting','quantity'],columns='metric',values='x',aggfunc='first',sort=False).to_string()); print(b[b.weighting=='All characteristics'].round(1).to_string()); print(b.groupby(['stage','weighting']).ess.first())
    if mode=='items':
        from sklearn.linear_model import LogisticRegression
        rw=rq.iloc[inc].reset_index(drop=True); g=lambda c:rw[c].to_numpy(float); bi=lambda c,f:np.where(np.isnan(g(c)),np.nan,f(g(c)))
        U={'Treated badly or unfairly at school due to race or ethnicity, sometimes or more often':('Q23',lambda x:x>=3),'Gay, lesbian, bisexual, other, or unsure identity':('Q64',lambda x:np.where(x==6,np.nan,x>=2)),'Transgender or unsure identity':('Q65',lambda x:np.where(x==4,np.nan,x>=2)),'Bullied at school':('Q24',lambda x:x==1),'Electronic bullying':('Q25',lambda x:x==1),'Missed school due to safety concerns':('Q14',lambda x:x>=2),'Threatened or injured with a weapon at school':('Q15',lambda x:x>=2),'Carried a gun':('Q13',lambda x:x>=2),'Witnessed neighborhood violence':('Q18',lambda x:x==1),'Sexual violence':('Q20',lambda x:x>=2),'Physical dating violence':('Q22',lambda x:x>=3),'Current marijuana use':('Q48',lambda x:x>=2),
        'Usual sleeping place other than the home of a parent':('Q86',lambda x:x>=2),'Emotional abuse by a parent':('Q89',lambda x:x>=3),'Physical abuse by a parent':('Q90',lambda x:x>=3),'Lived with a person with substance use problems':('Q100',lambda x:x==1),'Lived with a person with mental illness':('Q101',lambda x:x==1),'Incarceration of a parent or guardian':('Q102',lambda x:x==1),'Unfair discipline at school':('Q105',lambda x:x==1),'Social media use several times a day':('Q80',lambda x:x>=5),
        'Feels close to people at school':('Q103',lambda x:x<=2),'High parental monitoring':('Q104',lambda x:x>=4),'Basic needs met by an adult, most of the time or always':('Q99',lambda x:x>=4)}
        for c in sorted({v[0] for v in U.values()}): print(c,rw[c].value_counts(normalize=True,dropna=False).sort_index().round(3).to_dict())
        _,st,wt,ix,M=D['YRBSS']; rows=[]; sx,gr=num(y1,'SEX'),num(y1,'GRADE')
        for nm,(c,f) in U.items():
            z=bi(c,f)
            for j,t in enumerate(T): r=(st>=j)&~np.isnan(z); n_=M.shape[1]; rows.append((nm,t,'prevalence',*ci(100*(M@np.bincount(ix[r],wt[r]*z[r],n_))/(M@np.bincount(ix[r],wt[r],n_))),100*np.isnan(z[st>=j]).mean())); r=st>=j; rows.append((nm,t,'odds ratio',*ci(np.exp(ors(z[r],st[r]>j,sx[r],gr[r],wt[r],ix[r],M))),np.nan))
        z=pd.DataFrame(rows,columns='item stage quantity est lo hi missing'.split()); z.to_csv(R/'results/country_items.csv',index=False); z['x']=[f'{a:.2f}({b:.2f},{c:.2f})' for a,b,c in zip(z.est,z.lo,z.hi)]; print(z.pivot_table(index='item',columns=['quantity','stage'],values='x',aggfunc='first',sort=False).to_string(),flush=True)
        # models within YRBSS, five fold cross fitting by primary sampling unit, five repeats; penalty selected in inner folds
        def oh(D_): return np.concatenate([(lambda a:np.stack([np.where(np.isnan(a),-1,a)==v for v in np.unique(np.where(np.isnan(a),-1,a))[1 if len(np.unique(a))>1 else 0:]],1))(x) for x in D_],1).astype(float)
        L=LL['21']; con=lambda c:np.round(num(y1,c)/(12 if c=='AGE_M' else 60)); B21=oh([con(c) if c in('AGE_M','sleep_daily_min') else num(y1,c) for c in L]); IT=sorted({v[0] for v in U.values()}); IU=oh([g(c) for c in IT]+[g('raceeth')]); SETS_={'21 comparable predictors':B21,'21 comparable predictors and items without a KYRBS counterpart':np.c_[B21,IU]}; CS=[.003,.01,.03,.1]; RY=[np.ones(len(sy))]+list(DZ.replicate(cy,B,6)); out=[]
        def cv(X,e,wt,cl,rep):
            un=np.unique(cl); u=np.random.default_rng(100+rep).permutation(un); fo=dict(zip(u,np.arange(len(u))%5)); fo=np.array([fo[c] for c in cl]); p=np.zeros(len(e)); F=lambda C,i:LogisticRegression(C=C,max_iter=3000).fit(X[i],e[i],sample_weight=wt[i])
            for f in range(5):
                i=np.flatnonzero(fo!=f); inn=pd.factorize(fo[i])[0]
                sc=[np.mean([wauc(e[i[inn==k]],F(C,i[inn!=k]).predict_proba(X[i[inn==k]])[:,1],wt[i[inn==k]])[0] for k in range(4)]) for C in CS]; p[fo==f]=F(CS[int(np.argmax(sc))],i).predict_proba(X[fo==f])[:,1]
            return p
        for j,t in enumerate(T):
            q=sy>=j; e=(sy[q]>j).astype(float); P={n:Parallel(n_jobs=5)(delayed(cv)(X[q],e,wy[q]/wy[q].mean(),cy[q],r) for r in range(5)) for n,X in SETS_.items()}; pr=lambda wt_:np.average(e,weights=wt_); f=lambda p,x:(wauc(e,p,x)[0],1-np.average((p-e)**2,weights=x)/(pr(x)*(1-pr(x)))); E=np.array(Parallel(n_jobs=10)(delayed(lambda x:[np.mean([f(p,x) for p in v],0) for v in P.values()])(wy[q]*z[q]) for z in RY))
            for i,me in enumerate(('auroc','skill')):
                for n,a in enumerate(P): out.append((t,a,me,*ci(E[:,n,i])))
                out.append((t,'difference',me,*ci(E[:,1,i]-E[:,0,i])))
        z=pd.DataFrame(out,columns='stage model metric est lo hi'.split()); z.to_csv(R/'results/country_item_models.csv',index=False); print(z.round(4).to_string())
    if mode=='extra':
        sd=pd.concat([__import__('pyreadstat').read_sav(str(R/f'Raw data/kyrbs{y}.sav'),usecols=['OBS','S_SI']+(['M_STR_RS'] if y==2020 else []))[0].assign(YEAR=y) for y in range(2020,2025)]); k=dk.reset_index(drop=True); k['YEAR']=k.YEAR.astype(int); n0=len(k); assert not sd.duplicated(['YEAR','OBS']).any(); k=k.merge(sd,on=['YEAR','OBS'],how='left'); assert len(k)==n0 and k.S_SI.notna().mean()>.99
        rows=[]; E_={'KYRBS':np.where(k.S_SI.isna(),np.nan,k.S_SI==2),'YRBSS':np.where(rq.Q56.iloc[inc].isna(),np.nan,rq.Q56.iloc[inc]==1)}; C_={'KYRBS 2020':np.where((k.YEAR==2020)&k.M_STR_RS.notna()&(k.M_STR_RS<9999),k.M_STR_RS==5,np.nan)}
        for nm,Z in(('Ever sexual intercourse',E_),('Grades or career as the main cause of stress',C_)):
            for j,t in enumerate(T):
                ks={}
                for ds,z in Z.items():
                    x,st,wt,ix,M=D[ds[:5]]; r=(st>=j)&~np.isnan(z); n_=M.shape[1]; pv=100*(M@np.bincount(ix[r],wt[r]*z[r],n_))/(M@np.bincount(ix[r],wt[r],n_)); ks[ds]=pv; rows.append((nm,t,ds,'prevalence',*ci(pv),int(r.sum()),100*np.isnan(z[st>=j]).mean()))
                    o=ors(z[r],st[r]>j,num(x,'SEX')[r],num(x,'GRADE')[r],wt[r],ix[r],M); ks[ds,'o']=o; rows.append((nm,t,ds,'odds ratio',*ci(np.exp(o)),int(r.sum()),np.nan))
                if len(Z)>1: rows.append((nm,t,'YRBSS minus KYRBS','prevalence',*ci(ks['YRBSS']-ks['KYRBS']),0,np.nan)); rows.append((nm,t,'YRBSS to KYRBS','ratio of odds ratios',*ci(np.exp(ks['YRBSS','o']-ks['KYRBS','o'])),0,np.nan))
        z=pd.DataFrame(rows,columns='item stage data quantity est lo hi n missing'.split()); z.to_csv(R/'results/country_extra.csv',index=False); print(z.round(3).to_string())
    if mode=='recal':
        Q=np.load(R/'results/predictor_set_scores.npz'); Q={k:Q[k] for k in Q.files}; un=np.array(sorted(set(cy))); stra=np.array([x.split('_')[0] for x in un]); rows=[]
        def half(rep,j,k,ns):
            g=np.random.default_rng(1000+rep); A=set()
            for h_ in np.unique(stra): u=un[stra==h_]; A|=set(g.choice(u,len(u)//2+(len(u)%2)*int(g.integers(0,2)),replace=False))
            q=np.flatnonzero(sy>=j); inA=np.array([c in A for c in cy[q]]); e=(sy[q]>j).astype(float); p=Q[f'{k}|T{j+1}|YRBSS matched']; wt=wy[q]; a,b=np.flatnonzero(inA),np.flatnonzero(~inA); eb,wb=e[b],wt[b]; m_=np.average(eb,weights=wb); o=[]; one=np.ones((len(eb),1))
            def sc(pp): s_=np.average((pp-eb)**2,weights=wb); l=lgt(pp); return 1-s_/(m_*(1-m_)),m_/np.average(pp,weights=wb),irls(one,eb,wb,l)[0],irls(np.c_[one,l],eb,wb)[1]
            o.append((k,j,'none',0,*sc(p[b])))
            for n in ns:
                i=a if n==0 else g.choice(a,min(n,len(a)),replace=False); X1=np.ones((len(i),1)); b0=irls(X1,e[i],wt[i],lgt(p[i]))[0]; bb=irls(np.c_[X1,lgt(p[i])],e[i],wt[i]); o+=[(k,j,'intercept',n,*sc(ex(b0+lgt(p[b])))),(k,j,'intercept and slope',n,*sc(ex(bb[0]+bb[1]*lgt(p[b]))))]
            return o
        rs=Parallel(n_jobs=10)(delayed(half)(r,j,k,(50,100,200,500,1000,0)) for r in range(B) for j in range(3) for k in('21','40')); z=pd.DataFrame([x for y_ in rs for x in y_],columns='set stage update n skill oe intercept slope'.split()); z['stage']='T'+(z.stage+1).astype(str)
        g=z.groupby(['set','stage','update','n'],sort=False); o=pd.concat({c:g[c].quantile([.5,.025,.975]).unstack().set_axis(['median','lo','hi'],axis=1) for c in('skill','oe','intercept','slope')},names=['metric']).reset_index(); o=o.merge(g.skill.apply(lambda x:100*(x>0).mean()).rename('pct_better_than_reference').reset_index(),on=['set','stage','update','n']); o.to_csv(R/'results/country_recalibration.csv',index=False); print(o.round(3).to_string())
