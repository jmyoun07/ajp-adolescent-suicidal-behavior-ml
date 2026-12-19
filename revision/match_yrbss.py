"""YRBSS predictors recoded to the KYRBS response options, following the official KYRBS 2020 to 2024 questionnaires and the 2023 YRBS data user's guide.
Where a YRBSS option spans two KYRBS options, variant 'lower' uses the lower and 'upper' the higher one."""
import sys,importlib.util
import numpy as np,pandas as pd
from pathlib import Path
def raw(R):
    s=importlib.util.spec_from_file_location('b',R/'analysis/build_yrbss2023_selected_40predictor_reference.py'); b=importlib.util.module_from_spec(s); s.loader.exec_module(b)
    z=b.parse_sps(b.SPS_PATH); d=b.read_yrbss_fixed_width(z[0]); return d.apply(pd.to_numeric,errors='coerce') if d.Q41.dtype==object else d
GROUPS=dict(tobacco=['current_tobacco_type'],weight=['WC_MN'],alcohol_skip=['AC_DAYS','AC_DRUNK'],alcohol_levels=['AC_AMNT','AC_DRUNK'],muscle=['PA_MSC'],water=['F_WAT'],fruit_drink=['F_FRUIT','sweet_drink_freq'],violence=['V_TRT'])
def match(y,q,variant='lower',groups=None):
    u=variant=='upper'; y=y.copy(); G=set(GROUPS if groups is None else groups); a=lambda l,h:float(h if u else l)
    never=q.Q41.eq(1).to_numpy(); none30=(q.Q41.eq(1)|q.Q42.eq(1)).to_numpy()
    if 'tobacco' in G: y['current_tobacco_type']=y.current_tobacco_type.map({0:'0',1:'1',2:'2',3:'3'})
    if 'weight' in G: y['WC_MN']=q.Q67.map({1:2.,2:3.,3:4.,4:1.}).to_numpy()
    if 'alcohol_levels' in G:
        v=q.Q44.map({2:1.,3:2.,4:2.,5:3.,6:a(3,4),7:4.,8:a(4,5)}).to_numpy(copy=True); v[(none30|q.Q44.eq(1).to_numpy())]=9999; y['AC_AMNT']=v
        keep=y.AC_DRUNK.eq(9999).to_numpy(); v=q.Q43.map({1:1.,2:2.,3:2.,4:a(3,4),5:4.,6:4.,7:4.}).to_numpy(copy=True); v[keep]=9999; y['AC_DRUNK']=v
    if 'alcohol_skip' in G: y.loc[never,'AC_DAYS']=9999; y.loc[none30,'AC_DRUNK']=9999
    if 'muscle' in G: y['PA_MSC']=q.Q97.map({1:1.,2:2.,3:3.,4:4.,5:5.,6:7.,7:8.,8:9.}).to_numpy()
    if 'water' in G: y['F_WAT']=q.Q96.map({1:1.,2:1.,3:1.,4:2.,5:2.,6:3.,7:a(4,5)}).to_numpy()
    if 'fruit_drink' in G:
        for c,k in(('F_FRUIT','Q69'),('sweet_drink_freq','Q74')): y[c]=q[k].map({1:1.,2:2.,3:a(3,4),4:5.,5:6.,6:7.,7:7.}).to_numpy()
    if 'violence' in G: y['V_TRT']=q.Q16.map({1:1.,2:2.,3:a(3,4),4:a(5,6),5:7.,6:7.,7:7.,8:7.}).to_numpy()
    return y
