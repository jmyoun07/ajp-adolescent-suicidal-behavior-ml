"""Effect sizes of single characteristics in adolescents on the scale of May and Klonsky 2016 (Reviewer 1, comment 8).
Two contrasts, each with complete suicide responses: ideation without an attempt vs no suicidal response, and ideation with an attempt vs ideation without an attempt.
Attempts with and without a plan are included. d = ln(OR) * sqrt(3) / pi; weighted OR; 95% CI from 1,000 cluster bootstrap resamples. Output: results/correlate_effects.csv"""
from common import *
import design as DZ
import match_yrbss as H
B=1000; rng=np.random.default_rng(8)
d,w,_,_=load_kyrbs(); y=H.match(load_yrbss(),H.raw(R),'lower')
d['cl']=d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str); y['cl']=DZ.ylab(y); d['w']=w; y['w']=K.normalized_weight(y.W)
V={'Female sex':('SEX',lambda x:x==2),'Depressive sadness':('M_SAD',lambda x:x==2),'Frequent loneliness':('M_LON',lambda x:x>=4),'High stress':('M_STR',lambda x:x<=2),'Low economic status':('E_SES',lambda x:x>=4),'Low school record':('E_S_RCRD',lambda x:x>=4),
'Alcohol use in the past 30 days':('AC_DAYS',lambda x:(x>=2)&(x<=7)),'Current tobacco use':('current_tobacco_type',lambda x:x>=1),'Ever drug use':('drug_use_ever',lambda x:x==2),'Violence related treatment or fight':('V_TRT',lambda x:x>=2)}
rows=[]
for ds,x in(('KYRBS',d),('YRBSS',y)):
    i,p,a=(pd.to_numeric(x[c],errors='coerce') for c in('sui_ideation','sui_plan','sui_attempt')); ok=i.notna()&p.notna()&a.notna()
    none,ide,att=ok&(i==0)&(p==0)&(a==0),ok&(i==1)&(a==0),ok&(i==1)&(a==1); cl,u=pd.factorize(x.cl); mult=np.stack(list(DZ.replicate(np.asarray(u,dtype=str),B,8)))
    for nm,(v,f) in V.items():
        z=pd.to_numeric(x[v],errors='coerce'); m=z.notna()
        if m.sum()==0: continue
        e=f(z)
        for con,hi,lo in(('ideators vs nonsuicidal',ide,none),('attempters vs ideators',att,ide)):
            c=[np.bincount(cl,weights=np.where(m&g&(e==t),x.w,0),minlength=len(u)) for g in(hi,lo) for t in(True,False)]
            D=lambda M:np.log((M@c[0])*(M@c[3])/((M@c[1])*(M@c[2])))*np.sqrt(3)/np.pi
            b=D(mult); t=[float(q.sum()) for q in c]; rows.append((ds,nm,con,float(D(np.ones(len(u)))),*np.percentile(b,[2.5,97.5]),np.exp(float(D(np.ones(len(u))))*np.pi/np.sqrt(3)),100*t[0]/(t[0]+t[1]),100*t[2]/(t[2]+t[3]),int((m&hi).sum()),int((m&lo).sum())))
o=pd.DataFrame(rows,columns='data characteristic contrast est lo hi odds_ratio pct_high pct_low n_high n_low'.split()); o.to_csv(R/'results/correlate_effects.csv',index=False); print(o.round(3).to_string())
