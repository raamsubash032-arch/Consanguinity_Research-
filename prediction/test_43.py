"""Unit and regression tests. Artificial rows exercise numerical code only."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss,roc_auc_score
from src.cohort import features
from src.models import prep
from search43 import profiles,PROFILES,STAGES,inner,ranking,wloss
from selection43 import blend
from replay43 import serialize,transform,replay
from uncertainty43 import intervals
def test_space():
    assert profiles()==PROFILES
    assert len(PROFILES)==48 and sum(n*len(s) for n,s in STAGES)==252
    assert len(set(x['reg_lambda'] for x in PROFILES))>=6
    assert max(x['max_depth'] for x in PROFILES)==6
    assert ranking([dict(rounds=100,profile=3,loss=.7),dict(rounds=64,profile=20,loss=.7)])[0]['profile']==20
def test_development():
    v=pd.DataFrame({'cluster':np.repeat(np.arange(15),4),'mom':np.repeat(np.arange(30),2),'y':[0,0,0,1]*15})
    fold=inner(v)
    assert len(fold)==3 and sorted(np.concatenate([j for i,j in fold]))==list(range(len(v)))
    with pytest.raises(ValueError,match='overlap'):inner(v.assign(mom=1))
    with pytest.raises(ValueError,match='one-class'):inner(v.assign(y=0))
def test_columns():
    for outcome in ('infant','lbw'):
        for design in ('cluster','round'):
            f=features('retrospective','M3',outcome,design)
            g=features('retrospective','M4',outcome,design)
            assert set(g)-set(f)=={'first','second','uncle','other_blood'} and 'affinal' in f
            assert not set(g).intersection(['y','grams','alive','death_month','lbw','b7','cmc','mother','cluster'])
def test_loss_blend():
    p=np.array([.1,.52,.2,.4])
    q=np.array([.4,.2,.1,.3])
    y=np.array([0,1,0,1])
    w=np.array([1.,1.,2.,3.])
    for alpha in [0.,.3,1.]:
        pred=blend(p,q,alpha)
        assert wloss(y,pred,w)==pytest.approx(log_loss(y,pred,sample_weight=w))
    with pytest.raises(ValueError):wloss(y,np.ones(4)*np.nan,w)
    with pytest.raises(ValueError):intervals(np.array([1.,np.nan]))
@pytest.mark.parametrize('spline',[False,True])
def test_portable_preprocessing(spline):
    d=pd.DataFrame(dict(age=np.arange(16,36),order=list(range(1,6))*4,region=['alpha','beta']*10,first=[0,0,0,1]*5))
    test=d.copy()
    test.loc[0,'age']=51
    cols=list(d)
    pre=prep(cols,spline).fit(d)
    spec=serialize(pre)
    assert np.allclose(pre.transform(test),transform(test,spec),atol=1e-10,rtol=0)
def test_integrity(tmp_path):
    (tmp_path/'spec.json').write_text('{"sha256":"incorrect"}')
    (tmp_path/'trees.ubj').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='mismatch'):replay(tmp_path,None)

