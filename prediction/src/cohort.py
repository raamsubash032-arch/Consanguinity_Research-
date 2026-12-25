"""Input contract for a locally approved, harmonized birth extract. No identifiers in outputs."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

REGIONS=['Andhra Pradesh','Karnataka','Kerala','Tamil Nadu','Telangana','Puducherry']
BLOOD=['first','second','uncle','other_blood']
REL=BLOOD+['affinal']
BLOCKS={'M0':[], 'M1':['blood'], 'M2':BLOOD, 'M3':['affinal'], 'M4':REL}
SETS={'demographic':['age','region','religion','caste','residence'],
      'social':['education','wealth','residence'],'history':['order'],
      'booking_proxy':['order'],'retrospective':['age','order','education','wealth','residence','religion','caste','region','sex']}
KEYS=['round','stratum','psu','mother','birth','cmc','interview','unions','v005','relation','multiple','grams','alive','death_month']
def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def weights(d):
    n=d['round'].map({4:699686,5:724115})
    w=d.v005.astype(float)/1e6/n
    require((np.isfinite(w)&(w>0)&(d.v005%1==0)).all(),'invalid raw weight or round')
    if 'pool_weight' in d:
        require(np.allclose(w,d.pool_weight,rtol=1e-8,atol=0),'weight mismatch')
    return w

def cohort(df,endpoint):
    require(endpoint in ['lbw','infant','neonatal'],'endpoint')
    require(set(KEYS+SETS['retrospective'])<=set(df),'missing columns')
    d=df.copy()
    require(not d[[k for k in KEYS if k not in ['death_month','grams']]+['region']].isna().any().any(),'missing key or exposure')
    require(d.region.isin(REGIONS).all() and d.relation.isin(REL+['unrelated']).all(),'unknown region or relationship')
    for col in ['alive','multiple']:
        require(d[col].isin([0,1]).all(),col)
    for col in ['cmc','interview','unions']:
        require(((d[col]%1==0)&(d[col]>0)).all(),col)
    require(not d.duplicated(['round','mother','birth']).any(),'duplicate birth')
    d['w']=weights(d)
    d['cluster']=d.groupby(['round','psu']).ngroup()
    d['mom']=d.groupby(['round','mother']).ngroup()
    d['h']=d.groupby(['round','stratum']).ngroup()
    require(d.groupby('cluster')[['region','h']].nunique().max().max()==1,'PSU spans design cells')
    require(d.groupby('mom')[['cluster','relation','v005','interview']].nunique().max().max()==1,'mother spans clusters or inconsistent')
    delta=d.interview-d.cmc
    require((delta>=0).all(),'future birth')
    keep=d.unions.eq(1)
    if endpoint=='lbw':
        keep &= delta.between(0,59)&d.multiple.eq(0)&d.grams.notna()&(d.grams<9000)
        require((d.loc[keep,'grams']>0).all(),'invalid grams')
        y=d.grams.lt(2500)
    else:
        cutoff=12 if endpoint=='infant' else 1
        keep &= delta.between(cutoff,119 if cutoff==12 else 59)
        dead=keep&d.alive.eq(0)
        require(((d.death_month>=0)&(d.death_month<=delta+1)&(d.death_month%1==0))[dead].all(),'unresolved age at death')
        y=dead&d.death_month.lt(cutoff)
    d['y']=y.astype(int)
    for key in REL:
        d[key]=d.relation.eq(key).astype(int)
    d['blood']=d.relation.isin(BLOOD).astype(int)
    return d.loc[keep].reset_index(drop=True)

def features(mode,block,endpoint,design):
    base=SETS[mode].copy()
    if mode=='retrospective':
        if endpoint=='infant':
            base.append('multiple')
        if design in ['cluster','fold','repeat','region']:
            base.append('round')
    return base+BLOCKS[block]

def check_features(actual,*settings):
    require(list(actual)==features(*settings),'unauthorized or retained feature')

def disjoint(a,b):
    for k in ['mom','cluster']:
        require(not set(a[k]).intersection(b[k]),k+' overlap')

def split(d,design,seed=4204,region=None,fold=0):
    def cut(x,p):
        a,b=next(GroupShuffleSplit(1,test_size=p,random_state=seed).split(x,groups=x.cluster))
        return x.iloc[a],x.iloc[b]
    frac=.2
    if design in ['cluster','repeat']:
        dev,test=cut(d,.2)
        frac=.25
    elif design in ['round','later']:
        dev,test=d[d['round']==4],d[d['round']==5]
        if design=='later':
            test=test[test.cmc>dev.cmc.max()]
    elif design=='region':
        require(region in REGIONS,'region')
        dev,test=d[d.region!=region],d[d.region==region]
    elif design=='fold':
        a,b=list(GroupKFold(5,shuffle=True,random_state=seed).split(d,groups=d.cluster))[fold]
        dev,test=d.iloc[a],d.iloc[b]
    else:
        raise ValueError('design')
    train,cal=cut(dev,frac)
    for a,b in [(train,cal),(train,test),(cal,test)]:
        disjoint(a,b)
    for s in [train,cal,test]:
        require(s.y.nunique()==2,'empty or one-class split')
    return train,cal,test

