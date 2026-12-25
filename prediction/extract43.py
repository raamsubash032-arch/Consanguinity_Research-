"""Aggregate publication tables. This module never opens source microdata."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parent
KEYS=['lbw-cluster','lbw-round','infant-cluster','infant-round']
NAMES=['LBW, clusters','LBW, transfer','Infant death, clusters','Infant death, transfer']
CODE=['LBW / C','LBW / T','Infant / C','Infant / T']
MODELS=dict(lr='Logistic',prior='Original XGB',rf='Random forest',linear='Selected regression',xgb='Tuned XGB',mix='Blend')
def read(name):return json.loads((ROOT/name).read_text(encoding='utf8'))
def loadall():
    return {k:read('results/'+k+'.json') for k in KEYS}
def m(d,model='xgb',block='M4',mode='logit'):return d[block]['metrics'][model][mode]
def effect(d,contrast='xgb4-xgb3',measure='auc'):return d['intervals']['results'][contrast][measure]
def interval(v,digits=4,scale=1,signed=True):
    fmt=('+' if signed else '')+'.'+str(digits)+'f'
    a,b=[format(x*scale,fmt) for x in v['ci']]
    return format(scale*v['estimate'],fmt)+' ('+a+' to '+b+')'
def num(n,z=4):
    return f'{n:.{z}f}' if n is not None else 'NA'
def dump(out,name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/name).open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
def tables():
    out=ROOT/'tables'
    out.mkdir(exist_ok=True)
    scores,intervals,grid,selection,shap=[],[],[],[],[]
    source=loadall()
    for k,d in source.items():
        for block in ('M3','M4'):
            name=k+'-'+block+'.json'
            lock=read('locked/'+name)
            s=read('search/'+name)
            for trial in s['trials']:
                grid.append(dict(evaluation=k,block=block,profile=trial['profile'],trees=trial['rounds'],mean_log_loss=trial['loss'],
                          **{f'fold_{i+1}':x for i,x in enumerate(trial['folds'])}))
            selection.append(dict(evaluation=k,block=block,**d[block]['trees']['xgb']['settings'],
                    rounds=lock['xgb']['rounds'],profile=lock['xgb']['profile'],base_cv=lock['original']['loss'],
                    xgb_cv=lock['xgb']['loss'],linear=lock['logistic'],xgb_weight=lock['weight'],blend_cv=lock['loss']))
            for model in MODELS:
                for mode in ['raw','logit','isotonic']:
                    scores.append(dict(evaluation=k,block=block,algorithm=model,calibration=mode,**m(d,model,block,mode)))
        for comparison,results in d['intervals']['results'].items():
            for key,e in results.items():
                intervals.append(dict(evaluation=k,contrast=comparison,metric=key,value=e['estimate'],lower=e['ci'][0],
                      upper=e['ci'][1],lower_1000=e['first1000'][0],upper_1000=e['first1000'][1]))
        for group,x in d['M4']['shap']['importance'].items():
            shap.append(dict(evaluation=k,group=group,mean_absolute_raw_shap=x))
    assert len(scores)==144 and len(grid)==2016
    for name,rows in [('heldout',scores),('intervals',intervals),('search',grid),('selected',selection),('shap',shap)]:
        dump(out,name+'.csv',rows)
if __name__=='__main__':tables()

