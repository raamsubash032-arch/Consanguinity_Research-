"""Validate recorded aggregate checks, model selection and numerical reproducibility."""
from pathlib import Path
import sys,json,math
from search43 import PROFILES, STAGES, JOBS, read, ranking
def require(condition,label):
    if not condition:raise ValueError(label)
def check(root,reference=None):
    root=Path(root)
    require(read(root/'search/profiles.json')==PROFILES,'profile mismatch')
    n=0
    for end,design in JOBS:
        key=end+'-'+design
        d=read(root/'results'/(key+'.json'))
        I=d['intervals']
        require(I['replicates']==2000,'replicates')
        for b in ['M4','M3']:
            fn=key+'-'+b+'.json'
            a=read(root/'search'/fn)
            locked=read(root/'locked'/fn)
            rows=a['trials']
            n+=len(rows)
            require(len({(t['profile'],t['rounds']) for t in rows})==len(rows)==252,'duplicate trials')
            require(locked['xgb']==a['best']==ranking(rows)[0],'tree selection mismatch')
            require(all(len(t['folds'])==3 and math.isclose(sum(t['folds'])/3,t['loss'],abs_tol=1e-12) for t in rows),'fold scores')
            require(locked['weight']==min(locked['blend_scores'],key=lambda t:t['mean'])['xgb_weight'],'mixture selection')
            require(max(d[b]['reload_error'].values())<2e-6,'reload mismatch')
            require(d[b]['trees']['xgb']['splits']>0,'no split')
            require(d[b]['trees']['xgb']['settings']==PROFILES[a['best']['profile']],'settings')
            for model in ['lr','rf','linear','xgb','mix','prior']:
                v=d[b]['metrics'][model]['logit']
                require(all(math.isfinite(v[k]) for k in ['auc','loss','ap','slope','intercept','brier','oe']),'metrics')
        for model in ['xgb','mix','prior','lr']:
            for stat in ['auc','loss','brier']:
                diff=d['M4']['metrics'][model]['logit'][stat]-d['M3']['metrics'][model]['logit'][stat]
                e=I['results'][model+'4-'+model+'3'][stat]
                require(abs(diff-e['estimate'])<1e-8 and e['ci'][0]<=e['ci'][1],'paired contrast')
        require(d['M4']['shap']['max_additivity_error']<1e-4,'SHAP additivity')
        if reference:compare(d,read(Path(reference)/'results'/(key+'.json')),key)
    later=read(root/'results/later.json')
    for v in later.values():
        require(v['later_min_cmc']>v['prior_round_max_cmc'],'time ordering')
    if reference:compare(later,read(Path(reference)/'results/later.json'),'later')
    print(f'PASS. {n} configuration/round evaluations across eight searches. Four paired tests with 2000 draws each and two later-birth checks.')
def compare(x,y,key):
    if isinstance(y,dict):
        for k,v in y.items():compare(x[k],v,key+'/'+k)
    elif isinstance(y,list):
        for a,b in zip(x,y,strict=True):compare(a,b,key)
    elif isinstance(y,float):
        require(math.isclose(x,y,rel_tol=1e-6,abs_tol=1e-7),'review numerical change before typesetting '+key)
    else:require(x==y,'inconsistent '+key)
if __name__=='__main__':check(*sys.argv[1:])

