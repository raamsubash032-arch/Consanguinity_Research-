"""Conditional test-set bootstrap, paired on PSU multiplicities and fixed fitted scores."""
from .derived import load,adapter,cohort,require,Path,np,pd
from .cohort import split
from .models import fit,predict
from .metrics import recalibrate
from sklearn.metrics import roc_auc_score
import json,sys

def grouped_auc(y,p):
    idx=np.argsort(p)
    starts=np.r_[0,np.where(np.diff(p[idx])!=0)[0]+1]
    def auc(w):
        pos=np.add.reduceat((w*y)[idx],starts)
        neg=np.add.reduceat((w*(1-y))[idx],starts)
        return (pos@(neg.cumsum()-.5*neg))/(pos.sum()*neg.sum())
    return auc

def draws(c,n,seed):
    rng=np.random.default_rng(seed)
    psus=c.groupby('cluster').h.first()
    sizes=psus.groupby(psus).size()
    pos=psus.index.get_indexer(c.cluster)
    weights=c.w.to_numpy()
    # Sample m-1 PSUs with replacement within each non-singleton stratum.
    # Use the same multiplicity for every member of a PSU.
    for start in range(0,n,40):
        count=min(40,n-start)
        mult=np.ones((count,len(psus)))
        for m in sizes.unique():
            if m==1:continue
            ids=np.flatnonzero(psus.isin(sizes[sizes==m].index))
            ids=ids[np.argsort(psus.to_numpy()[ids])].reshape(-1,m)
            mult[:,ids]=rng.multinomial(m-1,np.ones(m)/m,size=(count,len(ids)))*m/(m-1)
        for row in mult:yield weights*row[pos]

def main(path,out):
    _,_,b=load(path)
    x=adapter(b)
    root=Path(out)
    for file in sorted(root.glob('*-*-*.json')):
        target=file.with_suffix('.ci')
        if target.exists():continue
        data=json.loads(file.read_text())
        cfg=data['config']
        a,cal,c=split(cohort(x,cfg['endpoint']),cfg['design'],cfg['seed'])
        y=c.y.to_numpy()
        functions=[]
        for k in ('M4','M3'):
            m=data['models'][k]
            cols=m['columns']
            pair=fit(a,cols,cfg['model'],m['selected'],cfg['scale'],cfg['seed'])
            options,_=recalibrate(cal.y.to_numpy(),predict(pair,cal,cols),cal.w,predict(pair,c,cols))
            pred=options['logit']
            f=grouped_auc(y,pred)
            require(np.isclose(f(c.w.to_numpy()),m['logit']['auc'],atol=1e-9,rtol=0),'refit AUC')
            require(np.isclose(f(np.ones(len(y))),roc_auc_score(y,pred)),'tie handling')
            functions.append(f)
        deltas=np.array([functions[0](w)-functions[1](w) for w in draws(c,2000,4204)])
        require(np.isfinite(deltas).all(),'bootstrap')
        record=dict(singletons=int(c.groupby('h').cluster.nunique().eq(1).sum()),strata=c.h.nunique(),
            ci=np.quantile(deltas,[.025,.975]).tolist(),first1000=np.quantile(deltas[:1000],[.025,.975]).tolist())
        print(file.stem,record,flush=True)
        target.write_text(json.dumps(record,default=int))
if __name__=='__main__':main(*sys.argv[1:])
