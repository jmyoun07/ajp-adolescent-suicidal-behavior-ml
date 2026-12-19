"""Stratified cluster bootstrap for KYRBS and YRBSS (Rao, Wu, and Yue rescaling).
In every stratum h with n_h primary sampling units, n_h - 1 units are drawn with replacement and weights are multiplied by n_h / (n_h - 1) times the number of draws.
KYRBS: strata are specific to each survey year and schools are the units. The random split leaves one school in some strata of a split; these strata are
collapsed with the neighboring stratum of the same year and school type, in the order of region and urbanicity. YRBSS: PSU codes are repeated across strata
and are nested within strata here. The frame always contains every unit of the survey (or split), also when a subgroup or later stage contains fewer units."""
import functools
import numpy as np,pandas as pd
from common import K,load_kyrbs,load_yrbss
def ylab(y): return (y.STRATA.astype(int).astype(str)+'_'+y.CLUSTER.astype(str)).to_numpy(str)
def _kind(nm): x=nm.split('_')[1]; return 'M' if x.startswith('중') else 'V' if x.startswith('특') else 'H'
def collapse(f):
    """f: one row per unit with columns g (year and school type), o (sorted stratum name), s (stratum); returns collapsed stratum labels"""
    out={}
    for g,z in f.groupby('g'):
        c=z.groupby('o').size().sort_index(); G=[]; cur=[]; n=0
        for o,k in c.items():
            cur.append(o); n+=k
            if n>=2: G.append(cur); cur=[]; n=0
        if cur: G[-1]+=cur
        for i,v in enumerate(G):
            for o in v: out[g,o]=f'{g}_{i}'
    return np.array([out[a,b] for a,b in zip(f.g,f.o)])
@functools.lru_cache(None)
def frames():
    d,w,m,s=load_kyrbs(); lab=(d.YEAR.astype(int).astype(str)+'_'+d.CLUSTER.astype(str)); F={}
    U=pd.DataFrame(dict(u=lab,y=d.YEAR.astype(int).astype(str),nm=d.STRATA_NM.astype(str),s=d.STRATA.astype(str),pos=np.arange(len(d)))); ids={k:set(lab.iloc[v]) for k,v in s.items()}; ids['development']=ids['train']|ids['tuning_validation']; ids['all']=set(lab)
    U=U.drop_duplicates('u'); U['g']=U.y+'_'+U.nm.map(_kind); U['o']=U.nm
    for k,v in ids.items():
        z=U[U.u.isin(v)].sort_values('u').reset_index(drop=True); F['KYRBS '+k]=(z.u.to_numpy(str),collapse(z),z.s.to_numpy(str))
    y=load_yrbss(); u=np.unique(ylab(y)); F['YRBSS']=(u,np.array([a.split('_')[0] for a in u]),np.array([a.split('_')[0] for a in u])); return F
def frame_of(lab):
    a=set(np.unique(np.asarray(lab,dtype=str)))
    for k in('YRBSS','KYRBS test','KYRBS calibration','KYRBS development','KYRBS all'):
        if a<=set(frames()[k][0]): return k
    raise ValueError('units not found in a frame')
def replicate(lab,B,seed=20261218,frame=None):
    """B x n matrix generator of weight multipliers aligned with lab"""
    u,h,_=frames()[frame or frame_of(lab)]; ix=np.searchsorted(u,np.asarray(lab,dtype=str)); g=np.random.default_rng(seed); S=[np.flatnonzero(h==k) for k in np.unique(h)]; assert min(map(len,S))>1
    for _ in range(B):
        v=np.zeros(len(u))
        for i in S: n=len(i); v[i]=np.bincount(g.integers(0,n,n-1),minlength=n)*n/(n-1)
        yield v[ix]
def unstratified(lab,B,seed=20261218):
    u,ix=np.unique(np.asarray(lab,dtype=str),return_inverse=True); g=np.random.default_rng(seed)
    for _ in range(B): yield np.bincount(g.integers(0,len(u),len(u)),minlength=len(u))[ix].astype(float)
if __name__=='__main__':
    for k,(u,h,s) in frames().items():
        c=pd.Series(h).value_counts(); q=pd.Series(s).value_counts(); print(k,'units',len(u),'strata',len(q),'with one unit',(q==1).sum(),'collapsed strata',len(c),'units per stratum',c.min(),c.median(),c.max())
