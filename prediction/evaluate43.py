"""Refit locked models, calibrate on separate PSUs, and release only aggregate results."""
from __future__ import annotations
from pathlib import Path
import gc,json,sys,time
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from src.cohort import split,cohort,features,require,BLOOD,REL
from src.metrics import metrics,recalibrate
from src.models import prep,trainweight
from search43 import PROFILES,SEED,JOBS,matrix,params,get_data,read,write
from selection43 import LOGISTIC,RF_SPEC,logistic,blend
from uncertainty43 import paired
from replay43 import save,replay

def audit_tree(booster):
    leaves=[t.count('"leaf"') for t in booster.get_dump(dump_format='json')]
    return dict(trees=len(leaves),nontrivial=sum(k>1 for k in leaves),splits=sum(leaves)-len(leaves))
def shap_result(pre,model,c,cols):
    d=c.sample(n=5000,random_state=SEED)
    X=xgb.DMatrix(pre.transform(d[cols]),nthread=1)
    phi=model.predict(X,pred_contribs=True)
    err=float(np.max(np.abs(phi.sum(axis=1)-model.predict(X,output_margin=True))))
    require(err<1e-4,'SHAP sum failure')
    names=pre.get_feature_names_out()
    groups={}
    for col in cols:
        name='relationship' if col in REL else col
        groups.setdefault(name,[]).extend(i for i,key in enumerate(names) if key==col or key.startswith(col+'_'))
    require(sorted(sum(groups.values(),[]))==list(range(phi.shape[1]-1)),'attribution coverage')
    def value(ix):return float(np.average(np.abs(phi[:,ix].sum(axis=1)),weights=d.w))
    groups['blood_only']=[i for i,v in enumerate(names) if any(v.startswith(k+'_') for k in BLOOD)]
    groups['marriage_only']=[i for i,v in enumerate(names) if v.startswith('affinal_')]
    return dict(n=len(d),max_additivity_error=err,importance={k:value(ix) for k,ix in groups.items()})
def check_bins(c,prob):
    idx=np.argsort(prob,kind='stable')
    w=c.w.to_numpy()
    y=c.y.to_numpy()
    intervals=[]
    for ix in np.array_split(idx,10):
        require(len(ix)>100,'small bin')
        intervals.append([float(np.average(v[ix],weights=w[ix])) for v in (prob,y)])
    return intervals
def scores(c,pb,pc,b,null,thresholds):
    modes,ab=recalibrate(b.y.to_numpy(),pb,b.w,pc)
    require(ab[1] is not None and ab[1]>0,'undefined or reversed calibration')
    result={k:metrics(c.y,v,c.w,null,thresholds) for k,v in modes.items()}
    result.update(ab=list(ab),deciles=check_bins(c,modes['logit']))
    return result,modes['logit']
def train_pair(a,b,c,end,design,block,lock,baseline,folder):
    cols=features('retrospective',block,end,design)
    require(cols==lock['columns'],'columns changed')
    null=float(np.average(a.y,weights=a.w))
    thresholds=[.05,.1,.15,.2] if end=='lbw' else [.01,.02,.03,.05]
    tr=prep(cols)
    X=tr.fit_transform(a[cols])
    Xb,Xc=[tr.transform(d[cols]) for d in [b,c]]
    ma=matrix(X,a)
    mb,mc=[xgb.DMatrix(arr,nthread=1) for arr in [Xb,Xc]]
    pb,pc,tab={},{},{}
    tree_info={}
    for name,key in [('prior','original'),('xgb','xgb')]:
        spec=lock[key]
        chosen=spec['profile']
        fitted=xgb.train(params(chosen),ma,num_boost_round=spec['rounds'])
        tree_info[name]=dict(**audit_tree(fitted),profile=chosen,settings=PROFILES[chosen])
        pb[name],pc[name]=fitted.predict(mb),fitted.predict(mc)
        if name=='xgb':tree=fitted
    weights=trainweight(a,'mean')
    baseline_fit=logistic('lr').fit(X,a.y,sample_weight=weights)
    key=lock['logistic']
    reg_pre=prep(cols,LOGISTIC[key][0])
    reg=logistic(key).fit(reg_pre.fit_transform(a[cols]),a.y,sample_weight=weights)
    require(all(m.n_iter_.max()<m.max_iter for m in (baseline_fit,reg)),'logistic did not converge')
    rf=RandomForestClassifier(random_state=SEED,n_estimators=150,n_jobs=1,**RF_SPEC).fit(X,a.y,sample_weight=weights)
    for data,v,x in [(b,pb,Xb),(c,pc,Xc)]:
        v['lr']=baseline_fit.predict_proba(x)[:,1]
        v['linear']=reg.predict_proba(reg_pre.transform(data[cols]))[:,1]
        v['mix']=blend(v['linear'],v['xgb'],lock['weight'])
        v['rf']=rf.predict_proba(x)[:,1]
    raw={}
    for key in pb:
        tab[key],raw[key]=scores(c,pb[key],pc[key],b,null,thresholds)
        if key in ('prior','lr'):
            old=read(baseline/f"{'lr' if key=='lr' else 'xgb'}-{design}-{end}.json")['models'][block]
            for field in ['auc','loss','ap','brier']:
                require(abs(tab[key]['logit'][field]-old['logit'][field])<1e-7,'v4.2 replay mismatch '+key+' '+field)
    info=dict(endpoint=end,design=design,features=block,weight=lock['weight'],linear_key=lock['logistic'],
              tree_settings=tree_info['xgb'],seed=SEED)
    save(folder,(tr,tree),(reg_pre,reg),info,{k:tab[k]['ab'] for k in ('xgb','linear','mix')})
    reproduced=replay(folder,c)
    err={k:float(np.max(np.abs(raw[k]-v))) for k,v in reproduced.items()}
    require(max(err.values())<2e-6,'model replay discrepancy')
    result=dict(metrics=tab,trees=tree_info,reload_error=err)
    if block=='M4':
        result['shap']=shap_result(tr,tree,c,cols)
        result['train_mean_weight']=float(weights.mean())
        result['null']=metrics(c.y,np.full(len(c),null),c.w,null,thresholds)
        # Deliberately unscaled pooled weights diagnose sensitivity to split constraints.
        probe=xgb.QuantileDMatrix(X,label=a.y.to_numpy(),weight=a.w.to_numpy(),nthread=1)
        result['tiny_weight_check']=audit_tree(xgb.train(params(lock['original']['profile']),probe,num_boost_round=100))
        result['tiny_weight_sum']=float(a.w.sum())
    print(end,design,block,'auc',[(k,round(tab[k]['logit']['auc'],5)) for k in tab],'replay',err,flush=True)
    return result,raw,thresholds
def run(archive,root,baseline,stream=False):
    root=Path(root)
    baseline=Path(baseline)
    out=root/'results'
    out.mkdir(parents=True,exist_ok=True)
    data=get_data(archive)
    for end,design in JOBS:
        name=end+'-'+design
        outpath=out/(name+'.json')
        if outpath.exists():continue
        work=[root/'locked'/(name+'-'+k+'.json') for k in ['M4','M3']]
        while not all(p.is_file() for p in work):
            if not stream:raise RuntimeError('Lock both models before testing')
            if (root/'failed').exists():raise RuntimeError('Selection interrupted')
            time.sleep(5)
        a,b,c=split(cohort(data,end),design,SEED)
        record=dict(partitions=[dict(n=len(p),events=int(p.y.sum()),clusters=p.cluster.nunique(),mothers=p.mom.nunique()) for p in (a,b,c)])
        allprobs={}
        for block,path in zip(['M4','M3'],work):
            record[block],prob,ts=train_pair(a,b,c,end,design,block,read(path),baseline,root/'private-models'/path.stem)
            allprobs.update({k+block[-1]:v for k,v in prob.items()})
            gc.collect()
        write(out/(name+'.scores'),record)
        record['intervals']=paired(c,allprobs,ts)
        for key,items in record['intervals']['results'].items():
            if '-' in key:continue
            for label,values in items.items():
                direct=record['M'+key[-1]]['metrics'][key[:-1]]['logit'][label]
                require(abs(direct-values['estimate'])<1e-8,'bootstrap metric mismatch '+label)
        for model,old in [('lr','lr'),('prior','xgb')]:
            historic=read(baseline/f'{old}-{design}-{end}.ci')
            interval=record['intervals']['results'][model+'4-'+model+'3']['auc']['ci']
            require(np.allclose(interval,historic['ci'],atol=1e-8,rtol=0),'bootstrap did not reproduce original limits')
        write(outpath,record)
        print(name,'completed paired uncertainty',flush=True)
if __name__=='__main__':run(*sys.argv[1:4],stream='--stream' in sys.argv)

