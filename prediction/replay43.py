"""Portable research-only evaluation of locally fitted models. No pickle loading."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import xgboost as xgb
from scipy.interpolate import BSpline
from scipy.special import expit
from src.metrics import score
from src.cohort import require
from search43 import read,write

def serialize(pre):
    num=pre.named_transformers_['num']
    cat=pre.named_transformers_['cat']
    columns={name:cols for name,_,cols in pre.transformers_}
    out=dict(numeric=columns['num'],categorical=columns['cat'],
             medians=num.steps[0][1].statistics_.tolist(),
             modes=cat.steps[0][1].statistics_.tolist(),
             levels=[v.tolist() for v in cat.steps[1][1].categories_],
             mean=num.steps[-1][1].mean_.tolist(),sd=num.steps[-1][1].scale_.tolist(),
             output=pre.get_feature_names_out().tolist())
    if len(num.steps)==3:
        out['splines']=[dict(t=s.t.tolist(),c=s.c.tolist(),k=int(s.k)) for s in num.steps[1][1].bsplines_]
    return out
def transform(frame,schema):
    parts=[]
    for i,k in enumerate(schema['numeric']):
        arr=frame[k].fillna(schema['medians'][i]).to_numpy(dtype=float)
        if 'splines' in schema:
            s=schema['splines'][i]
            spl=BSpline(**s)
            x=np.clip(arr,spl.t[spl.k],spl.t[-spl.k-1])
            parts.append(spl(x)[:,:-1])
        else:parts.append(arr)
    pieces=[(np.column_stack(parts)-schema['mean'])/schema['sd']]
    for name,mode,levels in zip(schema['categorical'],schema['modes'],schema['levels'],strict=True):
        v=frame[name].fillna(mode).to_numpy()
        for value in levels[1:]:
            pieces.append((v==value).astype(float))
    x=np.column_stack(pieces)
    require(x.shape[1]==len(schema['output']) and np.isfinite(x).all(),'invalid design matrix')
    return x
def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def save(path,tree,linear,settings,ab):
    path.mkdir(parents=True,exist_ok=True)
    tr,boost=tree
    pre,logit=linear
    model=path/'trees.ubj'
    boost.save_model(model)
    write(path/'spec.json',dict(purpose='Retrospective survey analysis only',**settings,sha256=digest(model),
        tree_schema=serialize(tr),linear_schema=serialize(pre),coefficients=logit.coef_[0].tolist(),
        intercept=float(logit.intercept_[0]),calibration=ab))
def replay(path,frame):
    spec=read(path/'spec.json')
    require(digest(path/'trees.ubj')==spec['sha256'],'model file mismatch')
    model=xgb.Booster(params=dict(nthread=1))
    model.load_model(path/'trees.ubj')
    p=model.predict(xgb.DMatrix(transform(frame,spec['tree_schema']),nthread=1))
    q=expit(transform(frame,spec['linear_schema'])@spec['coefficients']+spec['intercept'])
    weight=spec['weight']
    probs={'xgb':p,'linear':q,'mix':(1-weight)*q+weight*p.astype(float)}
    return {k:expit(a+b*score(probs[k])) for k,(a,b) in spec['calibration'].items()}

