"""Conditional uncertainty for paired weighted differences under common PSU draws."""
from __future__ import annotations
import numpy as np
from src.export_ci import draws,grouped_auc
from src.cohort import require
from search43 import SEED

PAIRS=[('xgb4','xgb3'),('mix4','mix3'),('lr4','lr3'),('prior4','prior3'),
       ('xgb4','prior4'),('xgb4','lr4'),('mix4','lr4'),('mix4','xgb4'),('mix4','prior4')]
def intervals(draw):
    require(np.isfinite(draw).all(),'invalid bootstrap result')
    return {k:np.quantile(d,[.025,.975],axis=0).tolist() for k,d in [('first1000',draw[:1000]),('ci',draw)]}
def paired(c,probs,thresholds):
    y=c.y.to_numpy()
    keys=list(dict.fromkeys(k for pair in PAIRS for k in pair))
    auc=[grouped_auc(y,probs[k]) for k in keys]
    psu,inv=np.unique(c.cluster.to_numpy(),return_inverse=True)
    # Aggregating additive score contributions at PSU level avoids a dense birth x draw matrix.
    w=c.w.to_numpy()
    idx=np.unique(inv,return_index=True)[1]
    grid=np.empty((len(keys),len(psu),3+len(thresholds)))
    def bycluster(v):return np.bincount(inv,weights=w*v,minlength=len(psu))
    for i,k in enumerate(keys):
        p=np.clip(probs[k].astype(float),1e-15,1-1e-15)
        terms=[np.ones_like(y),-np.where(y,np.log(p),np.log1p(-p)),(p-y)**2]
        terms.extend((p>=t)*(y-(1-y)*t/(1-t)) for t in thresholds)
        grid[i]=np.column_stack([bycluster(v) for v in terms])
    def summarize(weight):
        ag=(weight[idx]/w[idx])@grid
        return np.column_stack([[f(weight) for f in auc],ag[:,1:]/ag[:,:1]])
    score0=summarize(w)
    draws_array=np.stack([summarize(weight) for weight in draws(c,2000,SEED)])
    names=['auc','loss','brier']+['nb_'+str(t) for t in thresholds]
    out={}
    for i,k in enumerate(keys):
        out[k]={label:dict(estimate=score0[i,j],**intervals(draws_array[:,i,j])) for j,label in enumerate(names)}
    for plus,minus in PAIRS:
        a,b=keys.index(plus),keys.index(minus)
        out[plus+'-'+minus]={label:dict(estimate=score0[a,j]-score0[b,j],
            **intervals(draws_array[:,a,j]-draws_array[:,b,j])) for j,label in enumerate(names)}
    return dict(replicates=2000,strata=int(c.h.nunique()),fixed=int(c.groupby('h').cluster.nunique().eq(1).sum()),results=out)

