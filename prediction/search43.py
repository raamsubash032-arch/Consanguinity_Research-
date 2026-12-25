"""Training-only XGBoost search with fixed checkpoints and PSU-separated folds."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,time,hashlib,gc
from pathlib import Path
from typing import Any
import numpy as np
import xgboost as xgb
from sklearn.model_selection import GroupKFold
from src.cohort import cohort,split,features,disjoint,require
from src.derived import load,adapter,endpoints,DIGEST
from src.models import prep,GRIDS,trainweight

SEED=4204
STAGES=[(48,[16,32,64,100]),(16,[160,240,320]),(6,[440,600])]
JOBS=[(outcome,design) for design in ('round','cluster') for outcome in ('infant','lbw')]
def profiles():
    configs=[]
    def add(d,m,r,eta=.05,alpha=0.,row=1.,col=1.,gamma=0.):
        configs.append(dict(max_depth=int(d),min_child_weight=float(m),reg_lambda=float(r),
            learning_rate=float(eta),reg_alpha=float(alpha),subsample=float(row),colsample_bytree=float(col),gamma=float(gamma)))
    for p in GRIDS['xgb']:add(p['max_depth'],p['min_child_weight'],p['reg_lambda'])
    for d in [1,2,3,4]:
        add(d,5,5,.05,1.)
        add(d,20,25,.08,0.,.85,.8)
        add(d,2,2,.03,.1,.9,1.)
    rng=np.random.default_rng(4301)
    for _ in range(32):
        add(*[rng.choice(v) for v in ([1,2,3,4,5,6],[1,3,10,25,50,100,200],[.1,1,5,20,50,100],[.02,.035,.05,.08,.12,.16],
            [0,.1,.5,2,5],[.65,.8,.9,1.],[.6,.8,1.],[0,.1,.5,2])])
    require(len({str(c) for c in configs})==48,'duplicate configurations')
    return configs
PROFILES=profiles()
def params(idx):
    return dict(objective='binary:logistic',tree_method='hist',seed=SEED,nthread=1,**PROFILES[idx])
def get_data(archive):
    w,p,b=load(archive)
    counts={k:[len(d),int(d.y.sum())] for k,d in endpoints(p,b)}
    require(counts['lbw']==[50352,7689] and counts['infant']==[98326,2418],'wrong cohort')
    return adapter(b)
def inner(a):
    folds=list(GroupKFold(n_splits=3,shuffle=True,random_state=SEED).split(a,groups=a.cluster))
    require(np.array_equal(np.sort(np.concatenate([j for _,j in folds])),np.arange(len(a))),'fold coverage')
    for i,j in folds:
        disjoint(a.iloc[i],a.iloc[j])
        require(a.y.iloc[i].nunique()==2 and a.y.iloc[j].nunique()==2,'one-class fold')
    return folds
def matrix(x,d):
    return xgb.QuantileDMatrix(x,label=d.y.to_numpy(),weight=trainweight(d,'mean'),nthread=1)
def wloss(y,p,w):
    pred=np.clip(np.asarray(p,dtype=float),1e-15,1-1e-15)
    require(np.all(np.isfinite(pred)),'nonfinite predictions')
    return float(np.average(-np.where(y==1,np.log(pred),np.log1p(-pred)),weights=w))
def fold_data(a,cols,ij):
    i,j=ij
    t,v=a.iloc[i],a.iloc[j]
    tr=prep(cols)
    dt=matrix(tr.fit_transform(t[cols]),t)
    dv=xgb.DMatrix(tr.transform(v[cols]),nthread=1)
    return dt,dv,v.y.to_numpy(),v.w.to_numpy()
def fit_stage(fold,ids,rounds):
    dt,dv,y,w=fold
    losses={}
    for idx in ids:
        model=xgb.train(params(idx),dt,num_boost_round=rounds[-1],verbose_eval=False)
        for n in rounds:
            pred=model.predict(dv,iteration_range=(0,n))
            losses[(idx,n)]=wloss(y,pred,w)
    return losses
def ranking(trials):
    return sorted(trials,key=lambda row:(row['loss'],row['rounds'],row['profile']))
def write(path:Path,obj:Any):
    tmp=path.with_suffix('.inprogress')
    tmp.write_text(json.dumps(obj,allow_nan=False,default=lambda x:x.item(),indent=1),encoding='utf8')
    tmp.replace(path)
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def train_search(a,cols,out,pool):
    sig=hashlib.sha256(Path(__file__).read_bytes()+DIGEST.encode()).hexdigest()
    state=read(out) if out.exists() else dict(signature=sig,columns=cols,train_n=len(a),trials=[],stage=0)
    require(state['signature']==sig and state['columns']==cols and state['train_n']==len(a),'different run already at output')
    if state.get('best'):return state
    folds=[fold_data(a,cols,ix) for ix in inner(a)]
    start=time.monotonic()
    for stage,(count,steps) in enumerate(STAGES):
        if stage<state['stage']:continue
        ids=list(range(48)) if stage==0 else list(dict.fromkeys(v['profile'] for v in ranking(state['trials']) if v['profile'] in state['survivors']))[:count]
        require(len(ids)==count,'screening failed')
        pending=[pool.submit(fit_stage,f,ids,steps) for f in folds]
        result=[p.result() for p in pending]
        rows=state['trials']
        for key in result[0]:
            losses=[f[key] for f in result]
            rows.append(dict(profile=key[0],rounds=key[1],folds=losses,loss=float(np.mean(losses))))
        state.update(stage=stage+1,survivors=ids)
        if stage+1==len(STAGES):
            state['best']=ranking(rows)[0]
            state['prior']=ranking([v for v in rows if v['profile']<4 and v['rounds']==100])[0]
            require(len(rows)==252 and state['best']['loss']<=state['prior']['loss'],'search failed')
        write(out,state)
        print(out.stem,stage+1,len(rows),round(time.monotonic()-start,1),ranking(rows)[0],flush=True)
    return state
def run(archive,folder):
    root=Path(folder)
    root.mkdir(parents=True,exist_ok=True)
    print('Starting',xgb.__version__,len(PROFILES),flush=True)
    x=get_data(archive)
    print('Cohorts verified',flush=True)
    write(root/'profiles.json',PROFILES)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for end,design in JOBS:
            a,b,c=split(cohort(x,end),design,SEED)
            print(end,design,len(a),len(b),len(c),flush=True)
            for block in ['M4','M3']:
                cols=features('retrospective',block,end,design)
                train_search(a,cols,root/f'{end}-{design}-{block}.json',pool)
                gc.collect()
if __name__=='__main__':run(*sys.argv[1:])

