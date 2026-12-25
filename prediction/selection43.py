"""Choose the logistic comparator and probability mixture using training folds only."""
from __future__ import annotations
import sys,time
from pathlib import Path
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from src.models import prep,trainweight
from src.cohort import split,cohort,features,require
from search43 import SEED,PROFILES,JOBS,get_data,inner,wloss,read,write,params,matrix
LOGISTIC={'lr':(False,np.inf)}
for spline in (False,True):
    for c in [.001,.01,.1,1,10,100]:
        LOGISTIC[('spline' if spline else 'ridge')+str(c)]=(spline,c)
RF_SPEC={'max_depth':10,'min_samples_leaf':40}

def logistic(key):
    return LogisticRegression(C=LOGISTIC[key][1],max_iter=2000,random_state=SEED)
def dev_predictions(a,cols,folds,best):
    predictions={k:np.full(len(a),np.nan) for k in [*LOGISTIC,'xgb']}
    for i,j in folds:
        t,v=a.iloc[i],a.iloc[j]
        y=t.y.to_numpy()
        w=trainweight(t,'mean')
        for spline in (False,True):
            pre=prep(cols,spline)
            tx=pre.fit_transform(t[cols])
            vx=pre.transform(v[cols])
            if not spline:
                booster=xgb.train(params(best['profile']),matrix(tx,t),num_boost_round=best['rounds'])
                predictions['xgb'][j]=booster.predict(xgb.DMatrix(vx,nthread=1))
            for key,(spl,_) in LOGISTIC.items():
                if spl!=spline:continue
                m=logistic(key).fit(tx,y,sample_weight=w)
                require(m.n_iter_.max()<m.max_iter,'logistic fit did not converge')
                predictions[key][j]=m.predict_proba(vx)[:,1]
    return predictions
def mean_folds(y,w,folds,p):
    vals=[wloss(y[j],p[j],w[j]) for _,j in folds]
    return dict(mean=float(np.mean(vals)),folds=vals)
def blend(p,q,weight):
    return np.asarray(p,dtype=float)*(1-weight)+np.asarray(q,dtype=float)*weight
def lock(a,cols,state):
    require(state['stage']==3 and state['columns']==cols and state['train_n']==len(a),'inconsistent search')
    folds=inner(a)
    raw=dev_predictions(a,cols,folds,state['best'])
    y,w=a.y.to_numpy(),a.w.to_numpy()
    scores={k:mean_folds(y,w,folds,v) for k,v in raw.items()}
    require(np.allclose(scores['xgb']['folds'],state['best']['folds'],rtol=0,atol=1e-9),'winner replay mismatch')
    linear=min(LOGISTIC,key=lambda k:scores[k]['mean'])
    options=[dict(xgb_weight=i/10,**mean_folds(y,w,folds,blend(raw[linear],raw['xgb'],i/10))) for i in range(11)]
    choice=min(options,key=lambda r:r['mean'])
    return dict(columns=cols,fold_n=[len(j) for _,j in folds],xgb=state['best'],original=state['prior'],
                logistic=linear,scores=scores,blend_scores=options,weight=choice['xgb_weight'],loss=choice['mean'])
def run(archive,root,stream=False):
    root=Path(root)
    out=root/'locked'
    out.mkdir(parents=True,exist_ok=True)
    x=get_data(archive)
    for end,design in JOBS:
        train=split(cohort(x,end),design,SEED)[0]
        for block in ('M4','M3'):
            name=f'{end}-{design}-{block}.json'
            target=out/name
            if target.exists(): continue
            path=root/'search'/name
            while not path.exists() or read(path)['stage']!=3:
                if not stream:raise RuntimeError('Run the full training search first')
                if (root/'failed').exists():raise RuntimeError('Training was interrupted')
                time.sleep(5)
            state=read(path)
            cols=features('retrospective',block,end,design)
            choice=lock(train,cols,state)
            print(name,choice['logistic'],choice['weight'],choice['loss'],flush=True)
            write(target,choice)
if __name__=='__main__':run(sys.argv[1],sys.argv[2], '--stream' in sys.argv)

