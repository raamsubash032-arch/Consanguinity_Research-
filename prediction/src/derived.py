"""Local-only input adapter for the author-supplied v3 export."""
import hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from .cohort import require, cohort, REL
from .intake import NATIONAL

DIGEST='449eba4c85cf277cefab733674e7313d523aff5047b9407409756da1b37540f8'
FILES=['women_ever_married.csv','pregnancies_last5y.csv','births.csv']
TYPES=['First cousin','Second cousin','Uncle-niece','Other blood relative','Non-blood relative','Unrelated']
KEY=['survey_round','caseid']

def load(path):
    require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==DIGEST,'unexpected export')
    with ZipFile(path) as z:
        require(z.testzip() is None,'CRC')
        # Preserve the literal caste category None. Only blank cells mean missing.
        w,p,b=[pd.read_csv(z.open('NFHS_SouthIndia_consanguinity_datasets_v3/'+name),
            keep_default_na=False,na_values=[''],low_memory=False) for name in FILES]
    for d in (w,p,b): d["caseid"]=d.caseid.str.strip()
    require(not w.duplicated(KEY).any() and not b.duplicated(KEY+['bidx']).any(),'duplicate')
    require((w.consang==w.s311.between(1,5)).all(),'exposure')
    require((w.s310==w.s311.notna()).all(),'relationship branch')
    require((w.ctype==w.s311.map(dict(enumerate([TYPES[0]]+TYPES[:4]+[TYPES[4]]*2,1))).fillna('Unrelated')).all(),'relationship code')
    w['round']=w.survey_round.map({'NFHS-4':4,'NFHS-5':5})
    require(np.allclose(w.v005/w['round'].map(NATIONAL),w.w,atol=1e-10,rtol=1e-9),'weight mismatch')
    ref=w.set_index(KEY)
    for d in (p,b):
        aligned=ref.reindex(pd.MultiIndex.from_frame(d[KEY]))
        for col in ['v503','psu','strata','state_name','w','v008','v011','ctype','consang','religion','caste','edu','wealth','urban']:
            require((d[col].to_numpy()==aligned[col].to_numpy()).all(),'linkage '+col)
        d['v005']=aligned.v005.to_numpy()
        d['round']=aligned['round'].to_numpy()
    require(p.v503.eq(1).all() and (p.v008-p.cmc_end).between(0,59).all(),'pregnancy window')
    require(np.allclose((p.cmc_end-p.v011)/12,p.mat_age) and np.allclose((b.b3-b.v011)/12,b.mat_age),'age')
    require((b.age_mo==b.v008-b.b3).all(),'birth window')
    return w,p,b

def endpoints(p,b):
    live=p.ptype.eq('live birth')
    loss=p.ptype.isin(['miscarriage','stillbirth'])
    still=p.ptype.eq('stillbirth')
    single=b.v503.eq(1)&b.age_mo.between(0,59)&b.b0.eq(0)
    measured=single&b.m19.between(1,8999)
    death=b.b5.eq(0)
    require(b.loc[death,'b7'].notna().all(),'death age')
    for d,key,keep,y in [
        (p,'spont_loss',live|loss,loss),
        (p,'any_loss',live|loss|p.ptype.eq('abortion'),~live),
        (p,'stillbirth',live|still,still),
        (b,'lbw',measured,b.m19.lt(2500)),
        (b,'lbw_card',measured&b.m19a.eq(1),b.m19.lt(2500)),
        (b,'small_size',single&b.m18.between(1,5),b.m18.isin([4,5])),
        (b,'infant',b.v503.eq(1)&b.age_mo.between(12,119),death&b.b7.lt(12)),
        (b,'neonatal',b.v503.eq(1)&b.age_mo.between(1,59),death&b.b7.eq(0))]:
        require((keep==d['in_'+key+'_sample']).all(),'flag '+key)
        yield key,d[keep].assign(y=y[keep].astype(int))

def adapter(b):
    x=b.rename(columns=dict(strata='stratum',caseid='mother',bidx='birth',b3='cmc',v008='interview',
        v503='unions',m19='grams',b5='alive',b7='death_month',mat_age='age',bord='order',edu='education',
        urban='residence',state_name='region',male='sex')).copy()
    x['multiple']=x.b0.gt(0).astype(int)
    x['relation']=x.ctype.map(dict(zip(TYPES,REL+['unrelated'])))
    require((x.sex==x.b4.eq(1)).all(),'sex')
    for k in ['lbw','infant','neonatal']:
        d=cohort(x,k)
        require(len(d)==x['in_'+k+'_sample'].sum() and d['in_'+k+'_sample'].eq(1).all(),'ML cohort')
        require((d.y==d[{'lbw':'lbw'}.get(k,k+'_death')]).all(),'ML events')
    return x



