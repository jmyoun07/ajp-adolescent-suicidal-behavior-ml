"""Discrimination of the staged models judged without the frozen thresholds (Reviewer 1, comment 17).
Measures need no Korean threshold: AUROC, the highest balanced accuracy that any threshold could reach in the evaluated data, specificity at 80% sensitivity,
sensitivity at 80% specificity, AUPRC minus the event proportion, and the event proportion in the lowest and highest fifth of predicted probability.
Usage: discrimination_checks.py <B>; refit_sets.py must be run first"""
from common import *
import design as DZ
from joblib import Parallel,delayed
B=int(sys.argv[1]); T=['T1','T2','T3']; ME=['auroc','best_bacc','spec_at_sens80','sens_at_spec80','auprc_gain','low_fifth','high_fifth','fifth_difference','event_proportion']
def met(e,w,last,o):
    e,w=e[o],w[o]; a=np.cumsum(w*e)[last]; b=np.cumsum(w*(1-e))[last]; P,N=a[-1],b[-1]; s,f=np.r_[0,a/P],np.r_[0,b/N]; pr=P/(P+N)
    c=np.cumsum(w)/w.sum(); lo,hi=c>.8,c<=.2; g=lambda m:(w*e)[m].sum()/w[m].sum(); d=a+b; ok=d>0
    ap=(np.diff(np.r_[0,a])[ok]/P*(a[ok]/d[ok])).sum()
    return np.trapezoid(s,f) if hasattr(np,'trapezoid') else np.trapz(s,f),((s+1-f)/2).max(),1-f[np.argmax(s>=.8)],s[f<=.2].max(),ap-pr,g(lo),g(hi),g(hi)-g(lo),pr
def cell(k,t,ds,e,p,w,cl,seed):
    o=np.argsort(-p,kind='stable'); q=p[o]; last=np.flatnonzero(np.r_[q[1:]!=q[:-1],True]); M=np.array([met(e,x,last,o) for x in [w]+[w*r for r in DZ.replicate(cl,B,seed)]])
    return [(k,t,ds,m,M[0,j],*np.percentile(M[1:,j],[2.5,97.5])) for j,m in enumerate(ME)]
if __name__=='__main__':
    Z=np.load(R/'results/predictor_set_scores.npz'); F=np.load(R/'results/algorithm_cells/frame.npz',allow_pickle=True); J=[]
    for k in('40','28','21'):
        for j,t in enumerate(T):
            for ds,s,w,c,q,seed in(('KYRBS',F['sk'],F['wk'],F['ck'],Z[f'{k}|{t}|KYRBS'],1),('YRBSS',F['sy'],F['wy'],F['cy'],Z[f'{k}|{t}|YRBSS matched'],2)): r=s>=j; J.append((k,t,ds,(s[r]>j).astype(float),q,w[r],c[r],seed))
    o=pd.DataFrame([x for z in Parallel(n_jobs=12,batch_size=1)(delayed(cell)(*a) for a in J) for x in z],columns='set stage data metric est lo hi'.split()); o.to_csv(R/'results/discrimination_checks.csv',index=False)
    print(o.assign(v=[f'{a:.3f}({b:.3f},{c:.3f})' for a,b,c in zip(o.est,o.lo,o.hi)]).pivot(index=['set','stage','data'],columns='metric',values='v')[ME].to_string())
