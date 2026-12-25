# Read CSVs with keep_default_na=False: the caste category 'None' (no caste/tribe) must stay a category, not become missing.
import sys, math, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
from scipy import stats
D=sys.argv[1]
W=pd.read_csv(f"{D}/women_ever_married.csv",usecols=["psu","strata"],keep_default_na=False,na_values=[""])
P=pd.read_csv(f"{D}/pregnancies_last5y.csv",keep_default_na=False,na_values=[""]); B=pd.read_csv(f"{D}/births.csv",keep_default_na=False,na_values=[""])
frame=W.drop_duplicates()
print("frame PSUs",frame.psu.nunique(),"strata",frame.strata.nunique())
def fit(s,y,cat,num,keep_empty):
    X=pd.get_dummies(s[cat].astype(str),drop_first=True,dtype=float)
    for c in num: X[c]=s[c].astype(float)
    X=X.loc[:,X.std()>0]; X.insert(0,"const",1.0)
    # put consang first after const
    cols=["const","consang"]+[c for c in X.columns if c not in("const","consang")]
    X=X[cols] if "consang" in X else X
    w=s.w.values/s.w.mean(); Y=s[y].values.astype(float); Xv=X.values
    b=sm.GLM(Y,Xv,family=sm.families.Poisson(),var_weights=w).fit().params
    mu=np.exp(Xv@b); A=(Xv*(w*mu)[:,None]).T@Xv
    U=pd.DataFrame(Xv*(w*(Y-mu))[:,None]); U["psu"]=s.psu.values; U["strata"]=s.strata.values
    tot=U.groupby(["strata","psu"]).sum()
    if keep_empty:
        idx=pd.MultiIndex.from_frame(frame[["strata","psu"]]); tot=tot.reindex(idx.union(tot.index),fill_value=0.0)
    grand=tot.values.mean(0); M=np.zeros((Xv.shape[1],)*2)
    for h,g in tot.groupby(level=0):
        G=g.values;n=len(G)
        D_=G-G.mean(0) if n>1 else G-grand
        M+= (n/(n-1) if n>1 else 1)*D_.T@D_
    Ai=np.linalg.inv(A);V=Ai@M@Ai; i=list(X.columns).index("consang")
    be,se=b[i],math.sqrt(V[i,i]); p=2*(1-stats.norm.cdf(abs(be/se)))
    return f"{math.exp(be):.3f} ({math.exp(be-1.96*se):.3f}-{math.exp(be+1.96*se):.3f}) p={p:.4f} bonf={min(1,2*p):.4f}"
ag=lambda a: pd.cut(a,[0,20,25,30,35,100],right=False).astype(str)
P["agecat"]=ag(P.mat_age); B["agecat"]=ag(B.mat_age)
P["parc"]=P.prior_births.clip(upper=4); B["bordc"]=B.bord.clip(upper=4)
BASE=["edu","wealth","urban","religion","caste","state_name","survey_round"]
P_s=P[P.in_spont_loss_sample==1].assign(y=lambda x:(x.ptype!="live birth").astype(int))
P_a=P[P.in_any_loss_sample==1].assign(y=lambda x:(x.ptype!="live birth").astype(int))
P_sb=P[P.in_stillbirth_sample==1].assign(y=lambda x:(x.ptype=="stillbirth").astype(int))
lb=B[B.in_lbw_sample==1].assign(y=lambda x:x.lbw.astype(int)); cd=B[B.in_lbw_card_sample==1].assign(y=lambda x:x.lbw.astype(int))
sm_=B[B.in_small_size_sample==1].assign(y=lambda x:x.small_size.astype(int))
inf=B[B.in_infant_sample==1].assign(y=lambda x:x.infant_death); neo=B[B.in_neonatal_sample==1].assign(y=lambda x:x.neonatal_death)
spec={"spont":(P_s,"preg"),"anyloss":(P_a,"preg"),"still":(P_sb,"preg"),"lbw":(lb,"lbw"),"card":(cd,"lbw"),"small":(sm_,"lbw"),"infant":(inf,"mort"),"neonatal":(neo,"mort")}
for k,(s,t) in spec.items():
    if t=="preg": g=(["agecat","parc"],[]); l=([],["mat_age","prior_births"])
    elif t=="lbw": g=(["agecat","bordc","male"],[]); l=(["male"],["mat_age","bord"])
    else: g=(["agecat","bordc","male","twin"],[]); l=(["male","twin"],["mat_age","bord"])
    print(k,len(s),int(s.y.sum()),"| grouped(keep empty PSU):",fit(s,"y",g[0]+BASE,g[1]+["consang"],True),"| linear:",fit(s,"y",l[0]+BASE,l[1]+["consang"],True))
# unknown terminations bounding (linear)
U=P[P.ptype.isin(["live birth","miscarriage","stillbirth","unknown"])]
for lab,ev in [("unknown=non-event",0),("unknown=event",1)]:
    s=U.assign(y=lambda x:np.where(x.ptype=="unknown",ev,(x.ptype!="live birth").astype(int)))
    print(lab,len(s),fit(s,"y",BASE,["mat_age","prior_births","consang"],True))
