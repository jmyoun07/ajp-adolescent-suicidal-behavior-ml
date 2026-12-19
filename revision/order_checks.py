"""Order of the suicide items and the effect of excluding attempts without a plan (Editorial comment 2).
order: share of adolescents whose answers agree with each possible order of ideation, plan, and attempt, and conditional proportions.
add:   the integrated staged framework and conventional classification, unchanged, after excluded attempters are returned step by step.
Usage: order_checks.py <B> order | order_checks.py <B> add <40 or 21> <folder with the analysis files of that predictor set>"""
import sys,itertools
from pathlib import Path
if sys.argv[2]=='add': sys.path.insert(0,str(Path(sys.argv[4]).resolve()))
import joblib
from common import *
import design as DZ, match_yrbss as H
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
B=int(sys.argv[1]); OUT=Path(__file__).resolve().parent/'results'; T=['T1','T2','T3']; SU=('sui_ideation','sui_plan','sui_attempt')
d,w,m,s0=load_kyrbs(); y=H.match(load_yrbss(),H.raw(R),'lower'); wy=K.normalized_weight(y.W); g=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy(str); cy=DZ.ylab(y)
full=y[list(SU)].notna().all(axis=1).to_numpy(); bi=lambda x:[(x[c].to_numpy(float)==1) for c in SU]
def ci(fn,cl,wt,B=B):
    pt=fn(wt); bs=np.array([fn(wt*z) for z in DZ.replicate(cl,B)]); return pt,np.nanpercentile(bs,2.5,axis=0),np.nanpercentile(bs,97.5,axis=0)
if sys.argv[2]=='order':
    rows=[]
    for ds,x,wt,cl in(('KYRBS',d,w,g),('YRBSS',y[full],wy[full],cy[full])):
        v=dict(zip('IPA',bi(x))); I,P_,A=v['I'],v['P'],v['A']; an=I|P_|A; Q=[]
        for o in itertools.permutations('IPA'):
            a,b,c=(v[k] for k in o); ok=~((b&~a)|(c&~b)); Q+=[('consistent, any response',''.join(o),ok,an),('attempters retained',''.join(o),ok,A),('consistent, two or more responses',''.join(o),ok,(I.astype(int)+P_+A)>=2)]
        Q+=[('conditional','ideation among planners',I,P_),('conditional','ideation among attempters',I,A),('conditional','plan among attempters',P_,A),('conditional','plan among attempters with ideation',P_,A&I),('conditional','attempt among ideators with a plan',A,I&P_),('conditional','attempt among ideators without a plan',A,I&~P_),('conditional','attempt among adolescents without ideation or a plan',A,~I&~P_),('conditional','plan among ideators',P_,I),('conditional','plan among adolescents without ideation',P_,~I)]
        f=lambda q:np.array([(q*(a&b)).sum()/(q*b).sum() for _,_,a,b in Q]); p,l,h=ci(f,cl,wt); rows+=[(ds,k,n,p[i],l[i],h[i],int(b.sum())) for i,(k,n,a,b) in enumerate(Q)]
    F=pd.DataFrame(rows,columns=['data','quantity','item','est','lo','hi','n']); F.to_csv(OUT/'order_consistency.csv',index=False); print(F.round(4).to_string()); sys.exit()
ks=sys.argv[3]; sp=np.full(len(d),'',object)
for k,v in s0.items(): sp[np.isin(g,np.unique(g[v]))]=k
X={'KYRBS':K.clean_x_for_model(d[PREDS]),'YRBSS':K.clean_x_for_model(y[PREDS])}
M=joblib.load(R/'results/staged_primary.joblib'); M['C2']=joblib.load(R/'results/comp_plan.joblib')['best']; M['C3']=joblib.load(R/'results/comp_attempt.joblib')['best']; F4=joblib.load(R/'results/comp_multi.joblib')['best']
def mk(ds,x,ix,wt,cl):
    Z=X[ds].iloc[ix]; i,p,a=(q[ix] for q in bi(x)); v=dict(i=i,p=p,a=a,st=np.select([a,p,i],[3,2,1],0),w=wt[ix],cl=cl[ix]); v['q']={k:b['pipe'].predict_proba(Z[b['sel']])[:,1] for k,b in M.items()}; f=F4['pipe'].predict_proba(Z[F4['sel']]); v['q'].update(F2=f[:,2:].sum(1),F3=f[:,3]); return v
D=dict(cal=mk('KYRBS',d,s0['calibration'],w,g),KYRBS=mk('KYRBS',d,np.flatnonzero(sp=='test'),w,g),YRBSS=mk('YRBSS',y,np.flatnonzero(full),wy,cy)); f_=lambda q:logit(np.clip(q,1e-6,1-1e-6)).reshape(-1,1)
def platt(p,e,wt): l=LogisticRegression(C=np.inf,max_iter=1000).fit(f_(p),e,sample_weight=wt); return lambda q:l.predict_proba(f_(q))[:,1]
c=D['cal']; pl=[platt(c['q'][t][c['st']>=j],c['st'][c['st']>=j]>j,c['w'][c['st']>=j]) for j,t in enumerate(T)]
cm={(n,j):(q,platt(c['q'][q],c['st']>j,c['w'])) for n,L in(('single label',('T1','T1')),('direct binary',('C2','C3')),('four category',('F2','F3'))) for j,q in((1,L[0]),(2,L[1]))}
def wauc(e,p,wt):
    o=np.argsort(p,kind='mergesort'); e,p,wt=e[o].astype(float),p[o],wt[o]; k=np.r_[np.flatnonzero(np.diff(p)),len(p)-1]; cp=np.cumsum(wt*e)[k]; cn=np.cumsum(wt*(1-e))[k]; tp=np.diff(np.r_[0,cp]); fn=np.diff(np.r_[0,cn]); return np.sum(tp*(np.r_[0,cn[:-1]]+fn/2))/(cp[-1]*cn[-1])
MO=['staged','single label','direct binary','four category']; PO=['hierarchy consistent','ideation and attempt without a plan added','every attempt without a plan added','all patterns']; EP={1:'plan or attempt',2:'attempt'}; rows=[]
for ds in('KYRBS','YRBSS'):
    v=D[ds]; i,p,a,st=v['i'],v['p'],v['a'],v['st']; con=~((p|a)&~i|(a&~p)); pop=[con,con|(i&a&~p),con|(a&~p),np.ones(len(st),bool)]
    S={('staged',j):np.prod([pl[q](v['q'][T[q]]) for q in range(j+1)],0) for j in(1,2)}; S.update({(n,j):fn(v['q'][q]) for (n,j),(q,fn) in cm.items()})
    KY=[(n,j,k) for j in(1,2) for k in range(4) for n in MO]
    def fn(wt):
        A=np.array([[wauc((st>j)[pop[k]],S[n,j][pop[k]],wt[pop[k]]),(wt*(st>j))[pop[k]].sum()/(wt*S[n,j])[pop[k]].sum(),(wt*(st>j))[pop[k]].sum()/wt[pop[k]].sum()] for n,j,k in KY]).reshape(2,4,4,3)   # endpoint, population, model, metric
        return np.concatenate([A.ravel(),(A-A[:,:1]).ravel(),(A[:,:,:1]-A).ravel()])
    pt,lo,hi=ci(fn,v['cl'],v['w']); ix=0
    for q in('value','change from hierarchy consistent','staged minus model'):
        for j in(1,2):
            for k in range(4):
                for n in MO:
                    for me in('auroc','oe','prevalence'): rows.append((ks,ds,q,EP[j],PO[k],n,me,pt[ix],lo[ix],hi[ix],int(pop[k].sum()),int((st>j)[pop[k]].sum()))); ix+=1
F=pd.DataFrame(rows,columns=['set','data','quantity','endpoint','population','model','metric','est','lo','hi','n','events']); F.to_csv(OUT/f'order_added_{ks}.csv',index=False)
z=F[F.metric!='prevalence']; print(z.assign(t=z.apply(lambda r:f'{r.est:.3f} ({r.lo:.3f},{r.hi:.3f})',axis=1)).pivot_table(index=['data','endpoint','quantity','metric','population'],columns='model',values='t',aggfunc='first',sort=False).to_string())
