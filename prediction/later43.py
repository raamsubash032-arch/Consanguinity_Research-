"""Strict later-birth test specified in PLAN.md, with no refitting or model selection."""
from pathlib import Path
import sys
import numpy as np
from src.cohort import cohort,split,require
from src.metrics import metrics
from replay43 import replay
from search43 import get_data,read,write,SEED
from src.export_ci import draws,grouped_auc

def run(archive,root):
    root=Path(root)
    data=get_data(archive)
    rows={}
    for end in ['lbw','infant']:
        d=cohort(data,end)
        a,b,c=split(d,'later',SEED)
        train,cal,standard=split(d,'round',SEED)
        require(a.index.equals(train.index) and b.index.equals(cal.index),'trained on a different sample')
        require(c.cmc.min()>max(a.cmc.max(),b.cmc.max()),'calendar overlap')
        record=dict(n=len(c),events=int(c.y.sum()),test_clusters=c.cluster.nunique(),
            prior_round_max_cmc=int(max(a.cmc.max(),b.cmc.max())),later_min_cmc=int(c.cmc.min()),
            excluded_overlap=len(standard)-len(c),strata=c.h.nunique(),fixed=int(c.groupby('h').cluster.nunique().eq(1).sum()))
        require(record['events']>=20 and len(c)>100,'small test set')
        null=np.average(train.y,weights=train.w)
        funcs={}
        for block in ['M4','M3']:
            p=replay(root/'private-models'/f'{end}-round-{block}',c)
            record[block]={k:metrics(c.y,v,c.w,null,[]) for k,v in p.items()}
            for k in ('xgb','mix'):
                funcs[k+block]=grouped_auc(c.y.to_numpy(),p[k])
        estimates=np.array([[funcs[k+'M4'](w)-funcs[k+'M3'](w) for k in ['xgb','mix']] for w in draws(c,2000,SEED)])
        require(np.isfinite(estimates).all(),'later resample issue')
        for j,k in enumerate(['xgb','mix']):
            delta=record['M4'][k]['auc']-record['M3'][k]['auc']
            record[k+'_difference']=dict(estimate=delta,ci=np.quantile(estimates[:,j],[.025,.975]).tolist())
        print(end,len(c),record['events'],record['M4']['xgb']['auc'],record['xgb_difference'],flush=True)
        rows[end]=record
    write(root/'results'/'later.json',rows)
if __name__=='__main__':run(*sys.argv[1:])

