"""Data processing checks requested by the Editor (Editorial comment 1).
1 recount from the raw survey files, without the derived variables of the pipeline: suicide response patterns and skip code 9999 of every predictor that uses it.
2 retained and excluded participants in each survey, with differences, standardized mean differences (SMDs), and 95% CIs from the stratified cluster bootstrap.
Usage: editor_checks.py <B> <folder with the raw KYRBS .sav files>"""
import pyreadstat,itertools
from common import *
import design as DZ, match_yrbss as H
B=int(sys.argv[1]); KZ=Path(sys.argv[2]); n_=lambda s:pd.to_numeric(s,errors='coerce')
d,w,m,s=load_kyrbs(); yo=load_yrbss(); q=H.raw(R).reset_index(drop=True); y=H.match(yo,q,'lower'); wy=K.normalized_weight(y.W)
# 1 recount
L=[]
for yr in range(2020,2025):
    z,_=pyreadstat.read_sav(str(next(KZ.rglob(f'kyrbs{yr}.sav')))); z.columns=[c.upper() for c in z.columns]; z['YEAR']=yr; L.append(z[['YEAR','GRADE','M_SUI_CON','M_SUI_PLN','M_SUI_ATT','AC_LT','AC_DAYS','AC_DRUNK','AC_AMNT','TC_DAYS','TC_AMNT','W']].apply(n_))
k=pd.concat(L,ignore_index=True); k=k[k.GRADE.between(3,6)].reset_index(drop=True)
print('KYRBS codes',{c:sorted(k[c].dropna().unique()) for c in('M_SUI_CON','M_SUI_PLN','M_SUI_ATT')})
pk=np.stack([k.M_SUI_CON.eq(2),k.M_SUI_PLN.eq(2),k.M_SUI_ATT.eq(2)],1).astype(int); okk=k[['M_SUI_CON','M_SUI_PLN','M_SUI_ATT']].notna().all(axis=1).to_numpy()
py=np.stack([q.Q27.eq(1),q.Q28.eq(1),q.Q29.ge(2)],1).astype(int); oky=q[['Q27','Q28','Q29']].notna().all(axis=1).to_numpy()
rows=[('input','all',len(k),len(q)),('input','complete',int(okk.sum()),int(oky.sum())),('input','incomplete',int((~okk).sum()),int((~oky).sum()))]
for p in itertools.product((0,1),repeat=3): rows.append(('retained' if p in((0,0,0),(1,0,0),(1,1,0),(1,1,1)) else 'excluded',''.join(map(str,p)),int((okk&(pk==p).all(1)).sum()),int((oky&(py==p).all(1)).sum())))
T=pd.DataFrame(rows,columns=['status','pattern_ideation_plan_attempt','KYRBS','YRBSS']); T.to_csv(R/'results/editor_patterns.csv',index=False); print(T.to_string()); print(T.groupby('status')[['KYRBS','YRBSS']].sum())
fk=n_(d.sui_pattern_inconsistent).eq(1).to_numpy(); a=y[['sui_ideation','sui_plan','sui_attempt']].apply(n_); inc=a.isna().any(axis=1).to_numpy(); fy=n_(y.sui_pattern_inconsistent).eq(1).to_numpy()&~inc
ik=okk&((pk[:,0]==0)&(pk[:,1:].max(1)==1)|(pk[:,1]==0)&(pk[:,2]==1)); iy=oky&((py[:,0]==0)&(py[:,1:].max(1)==1)|(py[:,1]==0)&(py[:,2]==1))
print('flag identical with recount: KYRBS n',len(k)==len(d),int(ik.sum())==int(fk.sum()),'YRBSS',bool((iy==fy).all()),bool((~oky==inc).all()))
# skip code, every predictor
rt=(k.GRADE>0).to_numpy()&okk&~ik; ry=oky&~iy; nv=q.Q41.eq(1); no=nv|q.Q42.eq(1); ns=q.Q32.eq(1)|q.Q33.eq(1) if 'Q33' in q else None; out=[]
for c in PREDS:
    a_,b_,o_=n_(d[c]).eq(9999),n_(y[c]).eq(9999),n_(yo[c]).eq(9999)
    if not(a_.any() or b_.any() or o_.any()): continue
    f=lambda x,e,W,r:100*(W*e)[r&x.notna().to_numpy()].sum()/W[r&x.notna().to_numpy()].sum()
    out.append((c,f(d[c],a_.to_numpy(),w,m),f(yo[c],o_.to_numpy(),wy,ry),f(y[c],b_.to_numpy(),wy,ry),int((a_.to_numpy()&m).sum()),int((o_.to_numpy()&ry).sum()),int((b_.to_numpy()&ry).sum()),int(y[c].isna().to_numpy()[ry].sum())))
S=pd.DataFrame(out,columns=['predictor','KYRBS_pct','YRBSS_before_pct','YRBSS_after_pct','KYRBS_n','YRBSS_before_n','YRBSS_after_n','YRBSS_missing_n'])
for c,e in(('AC_DAYS',nv),('AC_DRUNK',no),('AC_AMNT',no)):
    S.loc[S.predictor==c,'YRBSS_rule_n']=int((e.to_numpy()&ry).sum()); S.loc[S.predictor==c,'YRBSS_disagree_n']=int((e.to_numpy()!=n_(y[c]).eq(9999).to_numpy())[ry].sum()); r_=k.AC_LT.eq(1) if c=='AC_DAYS' else k.AC_LT.eq(1)|k.AC_DAYS.eq(1); S.loc[S.predictor==c,'KYRBS_raw_disagree_n']=int((r_!=k[c].eq(9999)).sum())
    S.loc[S.predictor==c,'KYRBS_raw_code_n']=int(k.loc[rt,c].eq(9999).sum())
S.to_csv(R/'results/editor_skip_codes.csv',index=False); print(S.round(2).to_string())
# 2 retained and excluded
CH={'Female sex':('SEX',lambda z:z==2),'Age, years':('AGE_M',lambda z:z/12),'Depressive sadness':('M_SAD',lambda z:z==2),'High stress':('M_STR',lambda z:z<=2),'Frequent loneliness or poor mental health':('M_LON',lambda z:z>=4),'Low school record':('E_S_RCRD',lambda z:z>=4),
'Alcohol use in the past 30 days':('AC_DAYS',lambda z:(z>=2)&(z<=7)),'Current tobacco use':('current_tobacco_type',lambda z:z>=1),'Ever drug use':('drug_use_ever',lambda z:z==2),'Violence related treatment or fight':('V_TRT',lambda z:z>=2),'Sleep, minutes per day':('sleep_daily_min',lambda z:z),
'Suicidal ideation':('sui_ideation',lambda z:z==1),'Suicide plan':('sui_plan',lambda z:z==1),'Suicide attempt':('sui_attempt',lambda z:z==1)}
R_=[]
for ds,x,W,ex,lab in(('KYRBS',d,w,fk,(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy(str)),('YRBSS',y,wy,fy|inc,DZ.ylab(y))):
    E=[]; 
    for nm,(c,f) in CH.items():
        if c not in x or n_(x[c]).notna().sum()==0: continue
        z=n_(x[c]); o=z.notna().to_numpy(); e=np.where(o,f(z).astype(float),0.); E.append((nm,o.astype(float),e,e*e))
    u,ui=np.unique(lab,return_inverse=True); G=[]   # cluster totals make the bootstrap exact and fast
    for nm,o,e,e2 in E:
        for g in(0,1): r=(ex==g); G+= [np.bincount(ui,W*r*v,len(u)) for v in(o,e,e2)]
    G+= [np.bincount(ui,W*ex,len(u)),np.bincount(ui,W,len(u))]; G=np.stack(G)
    def st(mu):
        t=G@mu; A=t[:-2].reshape(len(E),2,3); p=A[:,:,1]/A[:,:,0]; v=A[:,:,2]/A[:,:,0]-p**2; return np.r_[np.stack([p[:,0],p[:,1],p[:,1]-p[:,0],(p[:,1]-p[:,0])/np.sqrt(v.mean(1))],1).ravel(),t[-2]/t[-1]]
    pt=st(np.ones(len(u))); bs=np.array([st(v) for v in DZ.replicate(u,B,frame='KYRBS all' if ds=='KYRBS' else 'YRBSS')]); lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
    for i,(nm,o,e,_) in enumerate(E):
        for j,q_ in enumerate(('retained','excluded','difference','smd')): R_.append((ds,nm,q_,pt[4*i+j],lo[4*i+j],hi[4*i+j],int((o*(ex==(1 if j else 0))).sum())))
    R_.append((ds,'excluded, weighted proportion','all',pt[-1],lo[-1],hi[-1],int(ex.sum())))
F=pd.DataFrame(R_,columns=['data','characteristic','quantity','est','lo','hi','n']); F.to_csv(R/'results/editor_excluded.csv',index=False)
print(F.assign(t=lambda t:t.apply(lambda r:f'{r.est:.3f} ({r.lo:.3f} to {r.hi:.3f})',axis=1)).pivot_table(index='characteristic',columns=['data','quantity'],values='t',aggfunc='first',sort=False).to_string())
