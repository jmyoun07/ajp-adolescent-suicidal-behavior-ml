import sys,json,warnings
from pathlib import Path
R=Path(__file__).resolve().parent; sys.path.insert(0,str(R/'analysis'))
import numpy as np,pandas as pd
import ml_stagewise_kyrbs as K
warnings.filterwarnings('ignore')
PREDS=pd.read_csv(R/'metadata/kyrbs2020_2024_40predictor_list.csv',encoding='utf-8-sig').predictor.tolist()
def load_kyrbs():
    d=pd.read_csv(R/'build/kyrbs2020_2024_paper_selected.csv',encoding='utf-8-sig',low_memory=False)
    d=d[pd.to_numeric(d.GRADE).between(3,6)].reset_index(drop=True); d['sui_stage_highest']=d.sui_stage_highest.astype(int)
    w=K.normalized_weight(d.W); m=(d.sui_pattern_inconsistent==0).to_numpy(); s=K.make_master_splits(d,m)
    return d,w,m,s
def load_yrbss():
    import match_yrbss as H; y=pd.read_csv(R/'results/yrbss2023_selected_40predictor_reference/yrbss2023_selected_40predictor_model_input.csv',low_memory=False)
    return H.match(y,H.raw(R),'lower')
