"""Corrected Fig. 5: stage specific SHAP beeswarms. Color is aligned so that red always means more of the named construct; gray marks missing responses and unordered categories."""
import joblib
from common import *
import matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':9})
S=joblib.load(R/'results/shap_values.joblib'); imp=pd.read_csv(R/'results/shap_importance.csv')
LAB=dict(SEX='Female sex',AGE_M='Age',GRADE='School grade',SCHOOL='School level (unordered)',STYPE='School type (unordered)',CTYPE='City size (unordered)',CITY='Province (unordered)',E_SES='Higher economic status',E_S_RCRD='Better school record',E_RES='Residence type (unordered)',family_composition='Family composition (unordered)',PR_HT='Poorer perceived health',PR_BI='Heavier perceived body image',adolescent_bmi_category='Body mass index category',WC_MN='Weight control (unordered)',I_SCH_TRT='School injury treatment',V_TRT='Violence related treatment',M_STR='Stress',M_SAD='Depressive sadness',M_LON='Loneliness',M_SLP_EN='Less sufficient sleep',AC_DAYS='Alcohol use days',AC_AMNT='Alcohol amount',AC_DRUNK='Drunkenness',current_tobacco_type='Current tobacco type (none to dual)',TC_AMNT='Cigarette amount',secondhand_smoke_any='Secondhand smoke',drug_use_ever='Ever drug use',PA_TOT='Physical activity days',vigorous_activity_days='Vigorous activity days',PA_MSC='Muscle exercise days',F_BR='Breakfast days',F_FRUIT='Fruit intake',sweet_drink_freq='Sweet drink intake',F_FASTFOOD='Fast food intake',F_WAT='Water intake',sleep_daily_min='Sleep duration',smartphone_daily_min='Smartphone time',sedentary_daily_min='Sedentary time',parental_education='Parental education (unordered)')
NOM={k for k,v in LAB.items() if 'unordered' in v}; REV={'M_STR','E_SES','E_S_RCRD'}
CM=LinearSegmentedColormap.from_list('d',['#2a78d6','#c9c8c4','#e34948']); GR='#4a4946'
def level(s,c):
    x=pd.to_numeric(s,errors='coerce').to_numpy(float).copy(); x[x==9999]=0     # nonuse is the lowest level of use
    if c in REV: x=-x
    if c in NOM: return np.full(len(x),np.nan)
    if c in K.CONTINUOUS_VARS: lo,hi=np.nanpercentile(x,[5,95])
    else: lo,hi=np.nanmin(x),np.nanmax(x)
    return np.clip((x-lo)/(hi-lo),0,1) if hi>lo else np.full(len(x),.5)
def swarm(v,rng,lim,h=.38,bins=220):
    b=np.clip(((v-lim[0])/(lim[1]-lim[0])*bins).astype(int),0,bins-1); n=np.bincount(b,minlength=bins); return rng.uniform(-1,1,len(v))*h*np.sqrt(n[b]/n.max())
T={'T1':'T1: ideation vs none (LightGBM)','T2':'T2: plan among ideators (random forest)','T3':'T3: attempt among planners (XGBoost)'}
U={'T1':'SHAP value (log odds of ideation)','T2':'SHAP value (probability of plan)','T3':'SHAP value (log odds of attempt)'}
fig,ax=plt.subplots(3,1,figsize=(7.2,9.9)); rng=np.random.default_rng(7)
for a,t,l in zip(ax,T,'ABC'):
    st=S[t]; top=imp[imp.stage==t].sort_values('rank').predictor.head(10).tolist(); A=st['S'][top].to_numpy(); lim=(A.min(),A.max()); pad=.03*(lim[1]-lim[0])
    for i,c in enumerate(top):
        v=st['S'][c].to_numpy(); z=level(st['raw'][c],c); y=len(top)-1-i+swarm(v,rng,lim); o=rng.permutation(len(v)); col=np.where(np.isnan(z)[:,None],mpl.colors.to_rgba(GR),CM(np.nan_to_num(z,nan=.5)))
        a.scatter(v[o],y[o],c=col[o],s=2.2 if len(v)>10000 else 4,linewidths=0,alpha=.8,rasterized=True,zorder=3)
    a.axvline(0,color='#52514e',lw=.8,zorder=2); a.set_yticks(range(len(top))); a.set_yticklabels([LAB[c] for c in top][::-1],fontsize=8.6); a.set_ylim(-.6,len(top)-.4); a.set_xlim(lim[0]-pad,lim[1]+pad)
    a.grid(axis='y',color='#e1e0d9',lw=.5,zorder=0); a.tick_params(length=0,axis='y'); a.tick_params(axis='x',labelsize=8.4,length=2.5); a.set_xlabel(U[t],fontsize=8.8)
    for s in('top','right','left'): a.spines[s].set_visible(False)
    a.set_title(f'{T[t]}, n = {len(st["raw"]):,}',loc='left',fontsize=9.6,fontweight='bold',pad=6); a.text(-.30,1.03,l,transform=a.transAxes,fontsize=12,fontweight='bold',va='bottom')
fig.subplots_adjust(left=.27,right=.985,top=.965,bottom=.105,hspace=.33)
cx=fig.add_axes([.40,.038,.30,.011]); cb=fig.colorbar(mpl.cm.ScalarMappable(cmap=CM),cax=cx,orientation='horizontal'); cb.set_ticks([0,1]); cb.set_ticklabels(['Lowest','Highest'],fontsize=8.2); cb.outline.set_visible(False); cx.tick_params(length=0); cx.set_title('Level of the named characteristic',fontsize=8.2,pad=3)
q=fig.add_axes([.74,.030,.24,.028]); q.axis('off'); q.scatter([.05],[.5],c=GR,s=22); q.text(.12,.5,'Missing or unordered',va='center',fontsize=8.2); q.set_xlim(0,1); q.set_ylim(0,1)
fig.savefig(R/'results/figure-1_v2.png',dpi=400,facecolor='white'); from PIL import Image
Image.open(R/'results/figure-1_v2.png').convert('RGB').save(R/'results/figure-1_v2.jpg',quality=93,dpi=(400,400)); print('ok')
