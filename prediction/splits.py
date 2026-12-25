"""Local sensitivity analysis. The source adapter enforces the original export fingerprint."""
from pathlib import Path
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from src.derived import load,adapter
from src.cohort import split,features,cohort
from src.models import fit,predict
from src.metrics import recalibrate
from src.export_ci import draws,grouped_auc

def main(archive):
    d=cohort(adapter(load(archive)[2]),'infant')
    rows=[]
    test=None
    for seed in range(4204,4209):
        a,b,c=split(d,'round',seed)
        if test is None:test=c.index
        assert c.index.equals(test) and len(test)==53691
        auc={}
        scores=[]
        for k in ('M0','M3','M4'):
            cols=features('retrospective',k,'infant','round')
            pair=fit(a,cols,'lr',{},'mean',seed)
            opts,ab=recalibrate(b.y.to_numpy(),predict(pair,b,cols),b.w,predict(pair,c,cols))
            assert ab[1]>0
            pp=opts['logit']
            f=grouped_auc(c.y.to_numpy(),pp)
            auc[k]=f(c.w.to_numpy())
            assert np.isclose(auc[k],roc_auc_score(c.y,pp,sample_weight=c.w),atol=1e-10,rtol=0)
            scores.append(f)
        rec=dict(seed=seed,sizes=[len(a),len(b),len(c)],auc=auc,conditional=auc['M4']-auc['M3'],joint=auc['M4']-auc['M0'])
        if seed==4204:
            delta=[scores[2](w)-scores[1](w) for w in draws(c,2000,4204)]
            rec['ci']=np.quantile(delta,[.025,.975]).tolist()
            assert np.isclose(rec['conditional'],.0045,atol=.00005)
            assert np.allclose(rec['ci'],[.0001,.0092],atol=.00005)
        print(rec,flush=True)
        rows.append(rec)
    Path('splits.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main(sys.argv[1])

