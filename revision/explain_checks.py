"""Algorithms and SHAP values (Editorial comment 3).
lr <B>:        paired AUROC difference of each of the five ensembles from logistic regression, both surveys, 40 and 21 predictors (run candidate_checks.py first)
shap <N> <P>:  SHAP values estimated again without TreeExplainer. P random orders (with the reversed order) of the original predictors, before any encoding, are passed through the complete
               fitted pipeline for N adolescents per stage; the reference adolescent is drawn from the development data of the same stage. Compared with the values in Fig. 5 (run shap_stage.py first).
rows:          the SHAP rows against the eligible rows derived directly from the responses, and the predictions against those in the performance tables.
Usage: explain_checks.py <raw data folder> lr|shap|rows ..."""
import sys; MODE=sys.argv[2]
src0=open('candidate_checks.py',encoding='utf-8').read(); exec(src0[:src0.index("if __name__==")].replace('Path(__file__)','Path("candidate_checks.py").resolve()'))
import joblib
from joblib import Parallel,delayed
from scipy.stats import spearmanr
def jb(e,ps,wt,Z): return np.array([[wauc(e,p,x)[0] for p in ps] for x in [wt]+[wt*z for z in Z]])
def lr(B):
    d,w,m,s,XK,S,XY,sy,wy,cy,ck=data(); te=s['test']; SP={'40':joblib.load(R/'results/staged_primary.joblib'),'21':joblib.load(R.parent/'repo21/results/staged_primary.joblib')}
    D={'KYRBS':('k',S[te],w[te],ck[te],1,XK.iloc[te]),'YRBSS':('y',sy,wy,cy,2,XY)}; J=[];L=[]
    for ds,(q,st,wt,cl,sd,X) in D.items():
        Z=list(DZ.replicate(cl,B,sd))
        for k in SETS:
            for j,t in enumerate(T):
                r=st>=j; ps=[]
                for a in ALG:
                    if a==BM[k].model[t]: b=SP[k][t]; ps.append(b['pipe'].predict_proba(X.loc[r][b['sel']])[:,1])
                    else: ps.append(np.load(C/f'{t}_{k}_{a}.npz')[q][r])
                J.append(((st[r]>j).astype(float),ps,wt[r],[z[r] for z in Z])); L.append((k,ds,t))
    res=Parallel(n_jobs=6,batch_size=1)(delayed(jb)(*x) for x in J); rows=[]; ci=lambda v:(v[0],*np.percentile(v[1:],[2.5,97.5]))
    for (k,ds,t),o in zip(L,res):
        for n,a in enumerate(ALG): rows.append((k,ds,t,a,'value',*ci(o[:,n]),a==BM[k].model[t])); rows.append((k,ds,t,a,'minus logistic regression',*ci(o[:,n]-o[:,0]),a==BM[k].model[t]))
    z=pd.DataFrame(rows,columns='set data stage algorithm quantity est lo hi selected'.split()); z.to_csv(R/'results/explain_logistic.csv',index=False); q=z[(z.quantity!='value')&(z.algorithm!=LR)]
    print(q.assign(v=q.apply(lambda r:f'{r.est:.3f} ({r.lo:.3f},{r.hi:.3f})'+'*'*r.selected,axis=1)).pivot_table(index=['set','data','stage'],columns='algorithm',values='v',aggfunc='first').to_string())
def walk(pipe,sel,x,bg,seed,P,lin):
    n,k=len(x),len(sel); g=np.random.default_rng(seed); X=x[sel].to_numpy(object); G=bg[sel].to_numpy(object); out=np.zeros((2,n,k))
    for p in range(P):
        for i0 in range(0,n,50):
            a=X[i0:i0+50]; c=len(a); o=np.stack([g.permutation(k) for _ in range(c)]); b=G[g.integers(0,len(G),c)]
            for od in(o,o[:,::-1]):
                rk=np.argsort(od,1); M=rk[:,None,:]<np.arange(k+1)[None,:,None]; F=np.where(M,a[:,None,:],b[:,None,:]).reshape(-1,k); F=pd.DataFrame(F,columns=sel).astype(x[sel].dtypes.to_dict()); f=pipe.predict_proba(F)[:,1].astype(float); f=(np.log(f/(1-f)) if lin else f).reshape(c,k+1); dl=np.diff(f,axis=1); np.add.at(out[p%2],(np.arange(i0,i0+c)[:,None],od),dl/2)
    return out
def shap_(N,P):
    d,w,m,s=load_kyrbs(); X=K.clean_x_for_model(d[PREDS]); st=d.sui_stage_highest.to_numpy(); M=joblib.load(R/'results/staged_primary.joblib'); V=joblib.load(R/'results/shap_values.joblib'); I=pd.read_csv(R/'results/shap_importance.csv'); dev=np.concatenate([s['train'],s['tuning_validation']]); rows=[]; ch=[]
    for j,t in enumerate(T):
        b=M[t]; sel=list(b['sel']); pipe=b['pipe']; mo=pipe.steps[-1][1]; mo.set_params(n_jobs=1); gg=np.flatnonzero(m&(st>=j)); r=gg[K.local_indices_from_master(gg,s['test'])]; assert (st[r]>=j).all() and np.array_equal(d.M_SAD.to_numpy()[r],V[t]['raw'].M_SAD.to_numpy())
        i=np.sort(np.random.default_rng(5).choice(len(r),min(N,len(r)),replace=False)); x=X.iloc[r[i]].reset_index(drop=True); bg=X.iloc[dev[st[dev]>=j]]; nj=10; q=sum(Parallel(n_jobs=nj)(delayed(walk)(pipe,sel,x,bg,100*j+h,P//nj,b['model']!='random_forest') for h in range(nj)))
        A=q.sum(0)/(P//nj*nj); H=q/(P//nj*nj/2); S_=V[t]['S'][sel].to_numpy()[i]; ww=w[r[i]]; im=lambda Q:(ww[:,None]*np.abs(Q)).sum(0)/ww.sum(); ia,is_=im(A),im(S_); pub=I[I.stage==t].set_index('predictor').published_procedure.reindex(sel).to_numpy(); sad=x.M_SAD.astype(str).str.startswith('2').to_numpy(); sad=d.M_SAD.to_numpy()[r[i]]==2; c=sel.index('M_SAD'); mn=lambda v,z:(ww[z]*v[z]).sum()/ww[z].sum(); top=lambda z,n:set(np.argsort(-z)[:n]); ic=[np.corrcoef(A[:,u],S_[:,u])[0,1] for u in np.argsort(-is_)[:10]]
        ch.append(dict(stage=t,model=b['model'],n=len(i),orders=2*(P//nj*nj),spearman=spearmanr(ia,is_)[0],spearman_original_procedure=spearmanr(ia,pub)[0],spearman_halves=spearmanr(im(H[0]),im(H[1]))[0],top10_shared=len(top(ia,10)&top(is_,10)),top10_shared_original=len(top(ia,10)&top(pub,10)),top3_shared=len(top(ia,3)&top(is_,3)),individual_corr_median=np.median(ic),individual_corr_min=np.min(ic),sad_corr=np.corrcoef(A[:,c],S_[:,c])[0,1],sad_yes=mn(A[:,c],sad),sad_no=mn(A[:,c],~sad),sad_yes_tree=mn(S_[:,c],sad),sad_no_tree=mn(S_[:,c],~sad),distress_share=sum(ia[sel.index(u)] for u in('M_SAD','M_LON','M_STR'))/ia.sum(),distress_share_tree=sum(is_[sel.index(u)] for u in('M_SAD','M_LON','M_STR'))/is_.sum()))
        ra,rs=(pd.Series(-z).rank().astype(int).to_numpy() for z in(ia,is_)); rows+=[(t,sel[u],ia[u],is_[u],ra[u],rs[u]) for u in np.argsort(-ia)]; print(ch[-1],flush=True)
    pd.DataFrame(ch).to_csv(R/'results/explain_shap_checks.csv',index=False); z=pd.DataFrame(rows,columns='stage predictor importance_independent importance_fig5 rank_independent rank_fig5'.split()); z.to_csv(R/'results/explain_shap_importance.csv',index=False); print(z[z.rank_independent<=10].round(3).to_string())
def rows_():      # eligible rows derived directly from the survey responses, and model output for the SHAP rows against the predictions used for the performance tables
    d,w,m,s=load_kyrbs(); X=K.clean_x_for_model(d[PREDS]); st=d.sui_stage_highest.to_numpy(); M=joblib.load(R/'results/staged_primary.joblib'); V=joblib.load(R/'results/shap_values.joblib'); Q=np.load(R/'results/predictor_set_scores.npz'); te=s['test']; out=[]
    for j,t in enumerate(T):
        r=te[st[te]>=j]; raw=V[t]['raw']; same=all(((raw[c].to_numpy()==d[c].to_numpy()[r])|(raw[c].isna().to_numpy()&d[c].isna().to_numpy()[r])).all() for c in raw.columns); p=M[t]['pipe'].predict_proba(X.iloc[r][M[t]['sel']])[:,1]
        out.append(dict(stage=t,n_eligible=len(r),n_shap=len(raw),identical_rows=bool(same),identical_outcome=bool(np.array_equal(np.asarray(V[t]['y']).astype(int),(st[r]>j).astype(int))),max_prediction_difference=float(np.abs(p-Q[f'40|{t}|KYRBS']).max())))
    z=pd.DataFrame(out); z.to_csv(R/'results/explain_rows.csv',index=False); print(z.to_string())
{'lr':lambda:lr(int(sys.argv[3])),'shap':lambda:shap_(int(sys.argv[3]),int(sys.argv[4])),'rows':rows_}[MODE]()
