"""Integrated staged framework (predicted eligibility) versus conventional classification.
Everything uses the KYRBS test split (n=33,946) and the full YRBSS T1 population (n=16,520)."""
import joblib
from common import *
import design as DZ
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
sp_=joblib.load(R/'results/staged_primary.joblib'); PROJ=Path(sys.argv[1]); B=int(sys.argv[2]) if len(sys.argv)>2 else 1000
T=['T1','T2','T3']; PUB={t:sp_[t]['thr_stored'] for t in ('T1','T2','T3')}
d,w,m,s=load_kyrbs(); y_=load_yrbss(); sp=joblib.load(R/'results/staged_primary.joblib'); comp={k:joblib.load(R/f'results/comp_{k}.joblib') for k in('plan','attempt','multi')}
XK=K.clean_x_for_model(d[PREDS]); XY=K.clean_x_for_model(y_[PREDS]); ym=(y_.sui_pattern_inconsistent==0).to_numpy(); yi=np.flatnonzero(ym)
P=lambda b,X:b['pipe'].predict_proba(X[b['sel']])
def platt(p,y,wt):
    f=lambda q:logit(np.clip(q,1e-6,1-1e-6)).reshape(-1,1); l=LogisticRegression(C=np.inf,max_iter=1000).fit(f(p),y,sample_weight=wt); return lambda q:l.predict_proba(f(q))[:,1]
def cum(Q): return np.stack([Q[:,1:].sum(1),Q[:,2:].sum(1),Q[:,3]],1)
cal=s['calibration']; tst=s['test']; stK=d.sui_stage_highest.to_numpy(); stY=y_.sui_stage_highest.fillna(-1).astype(int).to_numpy()
D={'cal':(XK.iloc[cal],stK[cal],w[cal],None),'KYRBS':(XK.iloc[tst],stK[tst],w[tst],(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)).to_numpy()[tst]),'YRBSS':(XY.iloc[yi],stY[yi],K.normalized_weight(y_.W)[yi],DZ.ylab(y_)[yi])}
raw={n:{t:P(sp[t],v[0])[:,1] for t in T} for n,v in D.items()}
_,sc,wc,_=D['cal']; pl={t:platt(raw['cal'][t][sc>=k],(sc[sc>=k]>=k+1).astype(int),wc[sc>=k]) for k,t in enumerate(T)}
def chain(n): return np.cumprod(np.stack([pl[t](raw[n][t]) for t in T],1),1)
def chain_raw(n): return np.cumprod(np.stack([raw[n][t] for t in T],1),1)
def pooled(which):
    f={}
    for n,v in D.items():
        f[n]=cum(P(comp['multi'][which],v[0])) if which else None
    return f
F={'staged':{n:chain(n) for n in D},'staged_raw':{n:chain_raw(n) for n in D}}
flat={'flat':pooled('best'),'flat_lr':pooled('logistic')}
flat['binary']={n:np.stack([raw[n]['T1'],P(comp['plan']['best'],v[0])[:,1],P(comp['attempt']['best'],v[0])[:,1]],1) for n,v in D.items()}
flat['pooled']={n:np.stack([raw[n]['T1']]*3,1) for n in D}   # single suicidality label: the T1 score reused for every endpoint
RAWF=flat
for k,f in flat.items():   # same calibration split, same Platt rule for each cumulative endpoint
    c=[platt(f['cal'][:,j],(sc>=j+1).astype(int),wc) for j in range(3)]; F[k]={n:np.stack([c[j](f[n][:,j]) for j in range(3)],1) for n in D}
THR={k:[K.optimize_threshold_balanced_accuracy((sc>=j+1).astype(int),f['cal'][:,j],wc)[0] for j in range(3)] for k,f in F.items()}
# hard cascade with the published frozen thresholds
def casc(n,th=PUB):
    a=raw[n]['T1']>=th['T1']; b=a&(raw[n]['T2']>=th['T2']); return np.stack([a,b,b&(raw[n]['T3']>=th['T3'])],1)
REF={t:sp[t]['thr'] for t in T}
def wauc(y,p,wt):
    o=np.argsort(p,kind='mergesort'); y,p,wt=y[o],p[o],wt[o]; e=np.r_[np.flatnonzero(np.diff(p)),len(p)-1]
    cp=np.cumsum(wt*y)[e]; cn=np.cumsum(wt*(1-y))[e]; tp=np.diff(np.r_[0,cp]); fn=np.diff(np.r_[0,cn]); 
    auc=np.sum(tp*(np.r_[0,cn[:-1]]+fn/2))/(cp[-1]*cn[-1]); TP=cp[-1]-np.r_[0,cp[:-1]]; FP=cn[-1]-np.r_[0,cn[:-1]]
    return auc,np.sum(tp/cp[-1]*TP/np.maximum(TP+FP,1e-300))
def ops(y,f,wt):
    tp=(wt*y*f).sum(); fp=(wt*(1-y)*f).sum(); P_=(wt*y).sum(); N_=(wt*(1-y)).sum(); se=tp/P_; spc=1-fp/N_; ppv=tp/(tp+fp) if tp+fp>0 else np.nan
    return dict(sens=se,spec=spc,ppv=ppv,npv=(N_-fp)/(N_-fp+P_-tp),flag=(tp+fp)/(P_+N_),f1=2*tp/(2*tp+fp+P_-tp),bacc=(se+spc)/2)
def topfrac(p,wt,fr):
    o=np.argsort(-p,kind='mergesort'); c=np.cumsum(wt[o])/wt.sum(); r=np.zeros(len(p)); r[o]=(c<=fr+1e-12); return r
EP=['ideation','plan','attempt']
def metrics(n,wt,full):
    X_,st,_,_=D[n]; out={}; C=casc(n); Cr=casc(n,REF)
    for j in range(3):
        y=(st>=j+1).astype(float); risk=st>=j
        for k,f in F.items():
            a,p=wauc(y,f[n][:,j],wt); q=f[n][:,j]; e=EP[j]; out[k,e,'auroc']=a; out[k,e,'auprc']=p; out[k,e,'brier']=(wt*(q-y)**2).sum()/wt.sum(); out[k,e,'oe']=(wt*y).sum()/(wt*q).sum()
            for kk,v in ops(y,(q>=THR[k][j]).astype(float),wt).items(): out[k,e,kk]=v
            # conditional ranking in the observed risk set
            z=(q/np.maximum(f[n][:,j-1],1e-12) if k not in('binary','pooled') else q) if j else q
            a2,p2=wauc(y[risk],z[risk],wt[risk]); out[k,e,'cond_auroc']=a2; out[k,e,'cond_auprc']=p2
        for lab,c in(('cascade',C),('cascade_rederived',Cr)):
            cj=c[:,j].astype(float); o=ops(y,cj,wt)
            for kk,v in o.items(): out[lab,e,kk]=v
            if lab=='cascade':
                for k in('flat','flat_lr','binary','pooled'):
                    for kk,v in ops(y,topfrac(F[k][n][:,j],wt,o['flag']),wt).items(): out[k+'_matched',e,kk]=v
                # observed eligibility counterpart (published design) and the losses upstream
                alone=(raw[n][T[j]]>=PUB[T[j]]); oo=ops(y[risk],alone[risk].astype(float),wt[risk])
                for kk,v in oo.items(): out['observed_elig',e,kk]=v
                if j: 
                    pe=c[:,j-1].astype(bool); out['cascade',e,'elig_n_share']=(wt*pe).sum()/wt.sum(); out['cascade',e,'elig_true_share']=(wt*pe*risk).sum()/(wt*pe).sum(); out['cascade',e,'true_elig_retained']=(wt*pe*risk).sum()/(wt*risk).sum(); out['cascade',e,'event_lost_upstream']=1-(wt*pe*y).sum()/(wt*y).sum()
                    oo=ops(y[pe],alone[pe].astype(float),wt[pe])
                    for kk,v in oo.items(): out['predicted_elig',e,kk]=v
                    for k,z in(('staged',raw[n][T[j]]),):
                        a3,p3=wauc(y[pe],z[pe],wt[pe]); out['predicted_elig',e,'auroc']=a3; out['predicted_elig',e,'auprc']=p3
    for k,f in F.items():
        out[k,'ordinal','incoh']=(wt*((f[n][:,1]>f[n][:,0]+1e-9)|(f[n][:,2]>f[n][:,1]+1e-9))).sum()/wt.sum()
        out[k,'ordinal','rps']=sum((wt*(f[n][:,j]-(st>=j+1))**2).sum() for j in range(3))/wt.sum()/3
    pred={'cascade':C.sum(1)}; 
    for k in('staged','flat','flat_lr','binary'): pred[k]=np.cumprod(np.stack([F[k][n][:,j]>=THR[k][j] for j in range(3)],1),1).sum(1)
    for k,ph in pred.items():
        O=np.zeros((4,4)); np.add.at(O,(st,ph),wt); O/=O.sum(); W=(np.subtract.outer(range(4),range(4))**2)/9; out[k,'ordinal','qwk']=1-(W*O).sum()/(W*np.outer(O.sum(1),O.sum(0))).sum(); out[k,'ordinal','acc']=np.trace(O)
        out[k,'ordinal','mae']=(np.abs(np.subtract.outer(range(4),range(4)))*O).sum()
        if full: pd.DataFrame(O).to_csv(R/f'results/confusion_{n}_{k}.csv')
    for pt in(.01,.02,.03,.05,.10,.15,.20,.30):
        for j in range(3):
            y=(st>=j+1)
            for k,f in F.items(): q=f[n][:,j]>=pt; out[k,EP[j],f'nb_{pt:.2f}']=((wt*(q&y)).sum()-(wt*(q&~y)).sum()*pt/(1-pt))/wt.sum()
            out['all',EP[j],f'nb_{pt:.2f}']=((wt*y).sum()-(wt*~y).sum()*pt/(1-pt))/wt.sum()
    return out
rows=[]
DS=sys.argv[3].split(',') if len(sys.argv)>3 else ['KYRBS','YRBSS']
for n in DS:
    wt=D[n][2]; pt=pd.Series(metrics(n,wt,True)); cl,ix=np.unique(D[n][3],return_inverse=True); bs=[]
    for mult in DZ.replicate(D[n][3],B): bs.append(pd.Series(metrics(n,wt*mult,False)))
    bs=pd.DataFrame(bs); 
    for key in pt.index: rows.append((n,*key,pt[key],*np.nanpercentile(bs[key],[2.5,97.5])))
    for k in('flat','flat_lr','binary','pooled'):
        for (kk,e,me) in pt.index:
            if kk=='staged' and (k,e,me) in pt.index: dl=bs[kk,e,me]-bs[k,e,me]; rows.append((n,f'diff:staged-{k}',e,me,pt[kk,e,me]-pt[k,e,me],*np.nanpercentile(dl,[2.5,97.5])))
            if kk=='cascade' and (k+'_matched',e,me) in pt.index: dl=bs[kk,e,me]-bs[k+'_matched',e,me]; rows.append((n,f'diff:cascade-{k}_matched',e,me,pt[kk,e,me]-pt[k+'_matched',e,me],*np.nanpercentile(dl,[2.5,97.5])))
    np.savez_compressed(R/f'results/scores_{n}.npz',st=D[n][1],w=wt,cl=ix,**{k:f[n] for k,f in F.items()},cascade=casc(n),raw=np.stack([raw[n][t] for t in T],1))
    print(n,'clusters',len(cl),'n',len(wt))
r=pd.DataFrame(rows,columns=['data','model','endpoint','metric','est','lo','hi']); r.to_csv(R/f'results/integrated_results_{"_".join(DS)}.csv',index=False)
json.dump(dict(thr=THR,pub=PUB,rederived=REF,best={k:comp[k]['best']['model'] for k in comp},val={k:{a:b['val'] for a,b in comp[k]['search'].items()} for k in comp}),open(R/'results/meta.json','w'),indent=1)
