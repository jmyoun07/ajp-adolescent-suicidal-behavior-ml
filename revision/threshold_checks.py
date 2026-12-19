"""Threshold selection criteria, and threshold selection separated from probability calibration (Reviewer 1, comment 13).
1 Five criteria, each applied to the selected models in the KYRBS calibration split and then frozen for the test split and YRBSS.
2 Uncertainty of the selected threshold: cluster bootstrap of the calibration split.
3 Recalibration without and with a change of threshold. Local updates in YRBSS are cross fitted in five folds of primary sampling units.
Usage: threshold_checks.py <raw data folder> <B>; refit_sets.py must be run first"""
from common import *
import design as DZ
import match_yrbss as H
from class_balance_checks import irls,lg,ex,SETS
from joblib import Parallel,delayed
PK=Path(sys.argv[1]); B=int(sys.argv[2]); T=['T1','T2','T3']; CR=['balanced accuracy','0.5','F1','event proportion','sensitivity 80%']
def choose(c,y,p,w):
    if c=='balanced accuracy': return K.optimize_threshold_balanced_accuracy(y.astype(int),p,w)[0]
    if c=='0.5': return .5
    o=np.argsort(-p,kind='stable'); p_,y_,w_=p[o],y[o],w[o]; last=np.r_[p_[1:]!=p_[:-1],True]; tp=np.cumsum(w_*y_)[last]; fl=np.cumsum(w_)[last]; u=p_[last]; P=(w*y).sum()
    if c=='F1': return float(u[np.argmax(2*tp/(fl+P))])
    if c=='event proportion': return float(u[np.argmin(np.abs(fl-P))])
    return float(u[np.argmax(tp/P>=.8)])
ME=['flagged','sens','spec','bacc','ppv','npv','oe','brier']
def met(e,p,f,w):
    a,b=(w*e).sum(),(w*(1-e)).sum(); tp,fp=(w*e*f).sum(),(w*(1-e)*f).sum(); s,c=tp/a,1-fp/b
    return [(tp+fp)/(a+b),s,c,(s+c)/2,tp/(tp+fp) if tp+fp else np.nan,(b-fp)/(a+b-tp-fp) if a+b>tp+fp else np.nan,a/(w*p).sum(),(w*(p-e)**2).sum()/(a+b)]
def draw(cl,w,seed):
    for x in DZ.replicate(cl,B,seed): yield w*x
def cell(k,t,ds,e,w,cl,V,seed):
    n=list(V); pt=np.array([met(e,p,f,w) for p,f in V.values()]); bs=np.array([[met(e,p,f,x) for p,f in V.values()] for x in draw(cl,w,seed)]); base=n.index('1 original') if '1 original' in n else 0
    o=[]
    for i,v in enumerate(n):
        for j,m in enumerate(ME):
            o.append((k,t,ds,v,'value',m,pt[i,j],*np.nanpercentile(bs[:,i,j],[2.5,97.5]))); o.append((k,t,ds,v,'difference',m,pt[i,j]-pt[base,j],*np.nanpercentile(bs[:,i,j]-bs[:,base,j],[2.5,97.5])))
    return o
def unc(k,t,Y,p,w,cl,E):
    th=np.array([choose('balanced accuracy',Y,p,x) for x in draw(cl,w,77)]); o=[(k,t,'threshold',*np.percentile(th,[2.5,50,97.5]))]
    for ds,(e,q,wt) in E.items():
        z=np.array([met(e,q,q>=h,wt) for h in th])
        for m in('flagged','sens','spec'): o.append((k,t,f'{ds} {m}',*np.percentile(z[:,ME.index(m)],[2.5,50,97.5])))
    return o
if __name__=='__main__':
    d,w,m,s=load_kyrbs(); y=H.match(load_yrbss(),H.raw(R),'lower'); XK,XY=(K.clean_x_for_model(x[PREDS]) for x in(d,y)); S=d.sui_stage_highest.to_numpy(); inc=np.flatnonzero((y.sui_pattern_inconsistent==0).to_numpy()); sy=y.sui_stage_highest.fillna(-1).astype(int).to_numpy()[inc]; wy=K.normalized_weight(y.W)[inc]; cy=DZ.ylab(y)[inc]; ck=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy(str)
    NM={t.name[:2]:t.name for t in K.TRANSITIONS}; Q=np.load(R/'results/predictor_set_scores.npz'); dev=np.concatenate([s['train'],s['tuning_validation']]); J=[]; U=[]; TH=[]
    for k in('40','28','21'):
        fd,lst=SETS[k]; I=PK/fd/'kyrbs_internal'; HP=json.load(open(I/'best_hyperparameters.json')); bm=pd.read_csv(I/'best_model_by_transition.csv').assign(t=lambda x:x.transition.str[:2]).set_index('t'); L=PREDS if lst is None else pd.read_csv(PK/'04_metadata'/lst,encoding='utf-8-sig').iloc[:,0].tolist()
        for j,t in enumerate(T):
            p=HP[f'{NM[t]}__{bm.model[t]}']; ix=lambda v:v[S[v]>=j]; tr,ca,te=ix(dev),ix(s['calibration']),ix(s['test']); Y=(S>j).astype(int); se=K.select_features_by_missingness(d.loc[ix(s['train']),L].reset_index(drop=True),L,p['missing_threshold']); fw=w[tr]*K.weighted_class_factor(Y[tr],p['class_balance']); fw/=fw.mean(); pipe=K.build_pipeline(bm.model[t],p,se); pipe.fit(XK.iloc[tr][se],Y[tr],model__sample_weight=fw)
            pc=pipe.predict_proba(XK.iloc[ca][se])[:,1]; pt=pipe.predict_proba(XK.iloc[te][se])[:,1]; py=Q[f'{k}|{t}|YRBSS matched']; assert np.abs(pt-Q[f'{k}|{t}|KYRBS']).max()<1e-9
            yc,wc=Y[ca].astype(float),w[ca]; th0=float(bm.calibration_threshold[t]); r=sy>=j; E={'KYRBS':(Y[te].astype(float),pt,w[te],ck[te]),'YRBSS':((sy[r]>j).astype(float),py,wy[r],cy[r])}
            th={c:(th0 if c=='balanced accuracy' else choose(c,yc,pc,wc)) for c in CR}; pi=(wc*yc).sum()/wc.sum(); TH+=[(k,t,c,v,pi,(1-pi)/pi,choose('balanced accuracy',yc,pc,wc)) for c,v in th.items()]
            pl=irls(np.c_[np.ones(len(ca)),lg(pc)],yc,wc); f1=lambda q:ex(pl[0]+pl[1]*lg(q)); U.append((k,t,yc,pc,wc,ck[ca],{a:b[:3] for a,b in E.items()}))
            for ds,(e,q,wt,cl) in E.items():
                J.append((k,t,ds,e,wt,cl,{'criterion '+c:(q,q>=v) for c,v in th.items()},1)); V={'1 original':(q,q>=th0),'2 KYRBS recalibration, threshold converted':(f1(q),f1(q)>=f1(np.array([th0]))[0])}
                if ds=='YRBSS':
                    cf=np.array([x.split('_')[1] for x in cl]); u=np.random.default_rng(13).permutation(np.unique(cf)); fo=dict(zip(u,np.arange(len(u))%5)); fo=np.array([fo[c] for c in cf]); a,b,h,hb=(np.zeros(len(e)) for _ in range(4))
                    for v in range(5):
                        i,o=fo!=v,fo==v; b0=irls(np.ones((i.sum(),1)),e[i],wt[i],lg(q[i]))[0]; b2=irls(np.c_[np.ones(i.sum()),lg(q[i])],e[i],wt[i]); a[o]=ex(b0+lg(q[o])); b[o]=ex(b2[0]+b2[1]*lg(q[o])); h[o]=choose('balanced accuracy',e[i],q[i],wt[i]); hb[o]=choose('balanced accuracy',e[i],ex(b0+lg(q[i])),wt[i])
                    V|={'3 YRBSS intercept update, original threshold':(a,a>=th0),'4 YRBSS logistic recalibration, original threshold':(b,b>=th0),'5 original probabilities, YRBSS threshold':(q,q>=h),'6 YRBSS intercept update and YRBSS threshold':(a,a>=hb)}; TH.append((k,t,'YRBSS balanced accuracy, mean of folds',h.mean(),np.average(e,weights=wt),np.nan,np.nan))
                J.append((k,t,ds,e,wt,cl,V,1))
    D=Parallel(n_jobs=14,batch_size=1)([delayed(cell)(*a) for a in J]+[delayed(unc)(*a) for a in U])
    c=pd.DataFrame([x for o in D[:len(J)] for x in o],columns='set stage data analysis kind metric est lo hi'.split()); c.to_csv(R/'results/threshold_effects.csv',index=False); u=pd.DataFrame([x for o in D[len(J):] for x in o],columns='set stage quantity lo median hi'.split()); u.to_csv(R/'results/threshold_uncertainty.csv',index=False); h=pd.DataFrame(TH,columns='set stage criterion threshold event_proportion implied_weight refitted'.split()); h.to_csv(R/'results/threshold_criteria.csv',index=False)
    print(h.round(4).to_string()); print(u.round(3).to_string()); v=c[(c.kind=='value')].pivot_table(index=['set','stage','data','analysis'],columns='metric',values='est')[ME]; print(v.round(3).to_string())
