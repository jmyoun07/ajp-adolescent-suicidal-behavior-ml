"""Selected hyperparameters of the conventional comparators and of the models developed with all response patterns (Reviewer 1, comment 12).
Usage: integrated_hyperparameters.py <results folder of the 40 predictor run> <results folder of the 21 predictor run>"""
import sys,joblib,pandas as pd
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'analysis'))
A,B=map(Path,sys.argv[1:3]); rows=[]
for k,G in(('40',A),('21',B)):
    for f in('plan','attempt','multi'):
        o=joblib.load(G/f'comp_{f}.joblib')
        for part in('best',)+(('logistic',) if f=='multi' else ()):
            m=o[part]['model']; rows+=[(k,f,part,m,a,str(v)) for a,v in o['search'][m]['params'].items()]
for f in('I1','I2','I3','IA','IU'):
    o=joblib.load(A/f'incl_{f}.joblib'); print(f,o.keys())
    rows+=[('40',f,'best',o['model'],a,str(v)) for a,v in (o['params'] if 'params' in o else o['search'][o['model']]['params']).items()]
d=pd.DataFrame(rows,columns='set model part algorithm parameter value'.split()); d.to_csv(A/'integrated_hyperparameters.csv',index=False); print(d[d.parameter=='class_balance'].to_string())
