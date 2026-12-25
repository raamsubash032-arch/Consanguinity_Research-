"""Independent grouped, linear and relationship-specific fits on the v3 author export."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import false_discovery_control
from src.derived import load, endpoints, KEY, TYPES

PSU=['survey_round','strata','psu']
def frame(x):
    return pd.MultiIndex.from_frame(x[PSU].drop_duplicates())
def ev(rr):
    v=max(rr,1/rr)
    return v+np.sqrt(v*(v-1))
def estimate(d,pop,terms='full',categorical=True,by_type=False):
    # Indicator blocks are constructed separately from the original code.
    n=len(d)
    def indicators(x):return pd.get_dummies(x,dtype=float,drop_first=True).to_numpy()
    z=np.array([d.ctype.eq(k).values for k in TYPES[:-1]]).T if by_type else d[['consang']].to_numpy()
    x=[np.ones(n),z]
    birth='prior_births' not in d
    if terms in ['age','full']:
        x.append(indicators(np.digitize(d.mat_age,[20,25,30,35])) if categorical else (d.mat_age.values-25)/5)
    if terms=='full':
        cnt=d.bord if birth else d.prior_births
        x.append(indicators(np.minimum(cnt,4)) if categorical else cnt)
        for name in ['edu','wealth','urban','religion','caste','state_name','survey_round']+(['male'] if birth else []):
            x.append(indicators(d[name]))
    if terms=='education':x.append(indicators(d.edu))
    X=np.column_stack(x)
    y=d.y.to_numpy()
    w=d.w.to_numpy()/d.w.mean()
    beta=np.zeros(X.shape[1])
    beta[0]=np.log(np.average(y,weights=w))
    for step in range(60):
        mu=np.exp(X@beta)
        root=(w*mu)**.5
        b,_,rank,_=np.linalg.lstsq(X*root[:,None],(y-mu)*w/root,rcond=None)
        assert rank==len(beta)
        beta+=b
        if max(abs(b))<1e-11:break
    else:raise ValueError('Convergence failure')
    mu=np.exp(X@beta)
    a=(X.T*(mu*w))@X
    influence=(w*(y-mu))[:,None]*(X@np.linalg.solve(a,np.eye(X.shape[1])[:,1:1+z.shape[1]]))
    totals=pd.DataFrame(influence,index=pd.MultiIndex.from_frame(d[PSU])).groupby(level=[0,1,2]).sum()
    assert not len(totals.index.difference(pop))
    v=totals.reindex(pop,fill_value=0)
    u=v.to_numpy()
    assert np.max(np.abs(u.sum(axis=0)))<1e-8
    var=np.zeros(z.shape[1])
    for indexes in v.groupby(level=[0,1]).indices.values():
        if len(indexes)>1:var+=len(indexes)*u[indexes].var(axis=0,ddof=1)
        else:var+=(u[indexes[0]]-u.mean(axis=0))**2
    se=np.sqrt(var)
    effects=beta[1:1+z.shape[1]]
    p=2*ndtr(-np.abs(effects/se))
    q=false_discovery_control(p)
    rows=[]
    for j,theta in enumerate(effects):
        rr,lo,hi=np.exp(theta+np.array([0,-1.96,1.96])*se[j])
        rows.append(dict(group=TYPES[j] if by_type else 'any blood',rr=rr,lo=lo,hi=hi,se=se[j],p=p[j],q=q[j],events=int(y@z[:,j]),e=ev(rr),limit=1.0 if lo<=1<=hi else ev(lo if lo>1 else hi)))
    return rows if by_type else rows[0]
def main(archive,stats):
    w,p,b=load(archive)
    pop=frame(w)
    src=json.loads(Path(stats).read_text())
    rec={'frame':len(pop),'ever_married_by_round':w.groupby(['state_name','survey_round']).size().unstack().to_dict()}
    live=p.loc[p.ptype.eq('live birth'),KEY+['cmc_end']]
    ref=b[KEY+['b3']].rename(columns={'b3':'cmc_end'}).drop_duplicates()
    matches=live.merge(ref,how='left',on=KEY+['cmc_end'],validate='many_to_one',indicator=True)
    rec['births']={'matched':int((matches._merge=='both').sum()),'calendar':len(live)}
    t=p.loc[~p.ptype.eq('live birth')].merge(w[KEY+['s234','v231']],on=KEY,validate='many_to_one')
    rec['known_dates_match']=int((t.cmc_end.eq(t.v231)&t.ptype.ne('unknown')).sum())
    rec['known_types']=int(t.ptype.ne('unknown').sum())
    rec['unknown']=int(t.ptype.eq('unknown').sum())
    print(rec,flush=True)
    for k,d in endpoints(p,b):
        if k not in ['spont_loss','lbw']:continue
        saved=next(item for item in src['results'] if item[0]==k)
        assert [len(d),int(d.y.sum())]==saved[1:3]
        res=rec[k]={}
        for use_bands,offset in [(True,11),(False,7)]:
            key='grouped' if use_bands else 'linear'
            fit=estimate(d,pop,categorical=use_bands)
            assert np.allclose([fit[u] for u in ['rr','lo','hi','p']],saved[offset:offset+4],atol=1e-8,rtol=0)
            res[key]=fit
            print(k,key,fit,'corrected',2*fit['p'],flush=True)
            if k=='lbw':
                sub=frame(d)
                part=estimate(d,sub,categorical=use_bands)
                res[key+'_restricted']=dict(psus=len(sub),**part)
                print('sample only',len(sub),2*part['p'],flush=True)
        if k=='spont_loss':
            for terms in ['crude','age','education']:
                res[terms]=estimate(d,pop,terms)
                print(terms,res[terms]['rr'],flush=True)
            def wt(v,mask):return np.average(v[mask],weights=d.w[mask])
            res['profile']=[[wt(d.mat_age,d.consang.eq(c)),wt(d.edu.eq('3high'),d.consang.eq(c))] for c in (1,0)]
            res['reported']=[wt(d.y,flag) for flag in [d.edu.eq('0none'),d.edu.eq('3high'),d.mat_age.ge(20)&d.mat_age.lt(25),d.mat_age.ge(35)]]
            print(res['profile'],res['reported'],flush=True)
        res['types']=estimate(d,pop,by_type=True)
        for row in res['types']:
            assert row['events']>=10
            print(row['group'],row['events'],*[round(row[v],5) for v in ['rr','lo','hi','q']],flush=True)
    Path('checks.json').write_text(json.dumps(rec,indent=2,allow_nan=False))
if __name__=='__main__':main(*sys.argv[1:])

