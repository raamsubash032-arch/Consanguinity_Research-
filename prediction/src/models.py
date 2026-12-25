import json
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder,SplineTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss
from xgboost import XGBClassifier
from .cohort import disjoint,require
from .metrics import valid

GRIDS={'lr':[dict(C='unpenalized')],'ridge':[dict(C=c) for c in [.01,.1,1,10]],
       'spline':[dict(C=c) for c in [.01,.1,1,10]],
       'rf':[dict(max_depth=d,min_samples_leaf=l) for d in [5,10] for l in [10,40]],
       'xgb':[dict(max_depth=d,min_child_weight=m,reg_lambda=r) for d,m,r in [(2,50,1),(3,50,10),(2,200,10),(3,200,1)]]}

def prep(cols,spline=False):
    num=[c for c in cols if c in ['age','order']]
    cat=[c for c in cols if c not in num]
    parts=[]
    if num:
        pipe=[SimpleImputer(strategy='median',keep_empty_features=True)]
        if spline:
            pipe.append(SplineTransformer(n_knots=4,degree=2,include_bias=False))
        pipe.append(StandardScaler())
        parts.append(('num',make_pipeline(*pipe),num))
    if cat:
        parts.append(('cat',make_pipeline(SimpleImputer(strategy='most_frequent',keep_empty_features=True),
                     OneHotEncoder(handle_unknown='ignore',drop='first',sparse_output=False)),cat))
    return ColumnTransformer(parts,verbose_feature_names_out=False)

def trainweight(d,mode):
    w=d.w.to_numpy()
    return {'mean':w/w.mean(),'pooled':w,'unit':np.ones(len(w)),'raw_scaled':w*1e6}[mode]

def fit(d,cols,model,params,scale,seed):
    tr=prep(cols,model=='spline')
    x=tr.fit_transform(d[cols])
    if model=='xgb':
        m=XGBClassifier(n_estimators=100,learning_rate=.05,n_jobs=1,random_state=seed,tree_method='hist',**params)
    elif model=='rf':
        m=RandomForestClassifier(n_estimators=150,random_state=seed,n_jobs=1,**params)
    else:
        if model=="lr": params=dict(C=np.inf)
        m=LogisticRegression(max_iter=2000,random_state=seed,**params)
    m.fit(x,d.y,sample_weight=trainweight(d,scale))
    return tr,m

def predict(pair,d,cols):
    t,m=pair
    return valid(m.predict_proba(t.transform(d[cols]))[:,1])

def optimize(d,cols,model,scale,seed):
    trials=[]
    for params in GRIDS[model]:
        loss=[]
        for i,j in GroupKFold(3,shuffle=True,random_state=seed).split(d,groups=d.cluster):
            a,b=d.iloc[i],d.iloc[j]
            disjoint(a,b)
            require(a.y.nunique()==2,'one class in training')
            p=predict(fit(a,cols,model,params,scale,seed),b,cols)
            loss.append(float(log_loss(b.y,p,labels=[0,1],sample_weight=b.w)))
        trials.append(dict(params=params,fold_loss=loss,mean=float(np.mean(loss))))
    best=min(trials,key=lambda x:x['mean'])
    return fit(d,cols,model,best['params'],scale,seed),trials,best['params']

def trees(m):
    counts=[s.count('"leaf"') for s in m.get_booster().get_dump(dump_format='json')]
    return dict(trees=len(counts),nontrivial=sum(x>1 for x in counts),splits=sum(counts)-len(counts),leaves=counts)

def explanation(pair,d,cols,seed):
    from xgboost import DMatrix
    from .cohort import REL
    tr,m=pair
    s=d.sample(min(len(d),5000),random_state=seed)
    x=DMatrix(tr.transform(s[cols]))
    phi=m.get_booster().predict(x,pred_contribs=True)
    require(np.allclose(phi.sum(1),m.get_booster().predict(x,output_margin=True),atol=1e-4),'SHAP additivity')
    keys=tr.get_feature_names_out()
    out={}
    for name in cols:
        g='relationship' if name in REL+['blood'] else name
        out.setdefault(g,[]).extend(i for i,k in enumerate(keys) if k==name or k.startswith(name+'_'))
    require(sorted(sum(out.values(),[]))==list(range(phi.shape[1]-1)),'unassigned attribution')
    return {g:[float(np.average(abs(phi[:,idx].sum(1)),weights=s.w)),float(np.average(abs(phi[:,idx]).sum(1),weights=s.w))] for g,idx in out.items()}


