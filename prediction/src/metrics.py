import numpy as np
from scipy.special import logit,expit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.isotonic import IsotonicRegression
from .cohort import require

def valid(p):
    p=np.asarray(p,float)
    require(np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'invalid probability')
    return p

def score(p):
    return logit(np.clip(valid(p),1e-9,1-1e-9))

def calibration(y,p,w):
    z=score(p)
    if np.ptp(z)<1e-10 or np.unique(y).size<2:
        return None,None
    x=np.column_stack([np.ones(len(z)),z])
    w=np.asarray(w)/np.sum(w)
    def obj(beta):
        f=x@beta
        return w@(np.logaddexp(0,f)-y*f),x.T@(w*(expit(f)-y))
    fit=minimize(obj,[0.,1.],jac=True,tol=1e-8)
    return tuple(fit.x) if fit.success and max(abs(fit.x))<100 else (None,None)

def recalibrate(y,pc,w,p):
    a,b=calibration(y,pc,w)
    iso=IsotonicRegression(out_of_bounds='clip').fit(pc,y,sample_weight=w)
    return {'raw':p,'isotonic':iso.predict(p),'logit':None if a is None else expit(a+b*score(p))},[a,b]

def metrics(y,p,w,null,thresholds):
    p=valid(p)
    y=np.asarray(y)
    w=np.asarray(w,float)
    require((w>=0).all() and np.isfinite(w).all() and w.sum()>0,'evaluation weights')
    w=w/w.sum()
    require(0<w@y<1 and np.unique(y[w>0]).size==2,'degenerate sample')
    bs=w@((y-p)**2)
    a,b=calibration(y[w>0],p[w>0],w[w>0])
    m=dict(auc=roc_auc_score(y,p,sample_weight=w),ap=average_precision_score(y,p,sample_weight=w),
           prevalence=w@y,brier=bs,skill=1-bs/(w@((y-null)**2)),loss=log_loss(y,p,sample_weight=w),
           intercept=a,slope=b,oe=w@y/(w@p) if w@p>0 else None)
    for t in thresholds:
        pred=(p>=t)
        tp,fp,tn,fn=[w@v for v in [pred*y,pred*(1-y),~pred*(1-y),~pred*y]]
        den=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        se,sp=tp/(tp+fn),tn/(tn+fp)
        for k,v in dict(sensitivity=se,specificity=sp,precision=tp/(tp+fp) if tp+fp else None,
                        f1=2*tp/(2*tp+fp+fn),balanced=(se+sp)/2,mcc=(tp*tn-fp*fn)/den if den else None,
                        nb=tp-fp*t/(1-t),all=(w@y-t)/(1-t),none=0.).items():
            m[f'{k}_{t}']=v
    return m

def survey_draws(d,n,seed):
    rng=np.random.default_rng(seed)
    strata=[np.unique(g.cluster,return_inverse=True) for _,g in d.groupby('h',sort=False)]
    positions=list(d.groupby('h',sort=False).indices.values())
    require(all(len(ids)>1 for ids,_ in strata),'singleton test stratum requires approved handling')
    for _ in range(n):
        factor=np.zeros(len(d))
        for (ids,inv),pos in zip(strata,positions):
            m=len(ids)
            factor[pos]=rng.multinomial(m-1,np.ones(m)/m)[inv]*m/(m-1)
        yield factor*d.w.to_numpy()

def contrast(a,b):
    return {k:a[k]-b[k] for k in a if a[k] is not None and b[k] is not None}

def paired(d,pred,null,thresholds,n,seed):
    pairs=[('M4','M3')]+[(m,'M0') for m in ['M1','M2','M3','M4']]
    samples={}
    failed=0
    for w in survey_draws(d,n,seed):
        if d.y[w>0].nunique()<2:
            failed+=1
            continue
        estimates={k:metrics(d.y,p,w,null,thresholds) for k,p in pred.items()}
        for a,b in pairs:
            if a in pred and b in pred:
                estimates[a+'-'+b]=contrast(estimates[a],estimates[b])
        for name,row in estimates.items():
            for k,v in row.items():
                if v is not None and np.isfinite(v):
                    samples.setdefault(name+'/'+k,[]).append(v)
    return dict(requested=n,degenerate=failed,summary={k:dict(valid=len(v),ci=np.quantile(v,[.025,.975]).tolist() if len(v)>=100 else None,
          first1000=np.quantile(v[:1000],[.025,.975]).tolist() if len(v)>=1000 else None) for k,v in samples.items()})

