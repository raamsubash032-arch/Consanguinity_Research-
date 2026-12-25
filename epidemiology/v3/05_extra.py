import pandas as pd, numpy as np, json, sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"v3"); from svy import *
W=pd.read_pickle("v3/women.pkl"); B=pd.read_pickle("v3/births.pkl")
J=json.load(open("results/v3_stats.json")); X={}
# Table I: prevalence among ever-married women
def wp(g): return 100*np.average(g.consang,weights=g.w)
T={}
for (st,r),g in W.groupby(["state_name","survey_round"]): T[f"{st}|{r}"]=dict(N=len(g),unwt=100*g.consang.mean(),wtd=wp(g))
for st,g in W.groupby("state_name"): T[f"{st}|Pooled"]=dict(N=len(g),unwt=100*g.consang.mean(),wtd=wp(g))
for r,g in W.groupby("survey_round"): T[f"All|{r}"]=dict(N=len(g),unwt=100*g.consang.mean(),wtd=wp(g))
T["All|Pooled"]=dict(N=len(W),unwt=100*W.consang.mean(),wtd=wp(W))
X["prevalence"]=T
X["type_dist_wtd"]={t:100*W.loc[W.ctype==t,"w"].sum()/W.w.sum() for t in W.ctype.unique()}
# LBW: recorded-weight share by state x round (recent singleton births, once-married)
R=B[(B.age_mo<60)&(B.v503==1)&(B.twin==0)].copy(); R["has_bw"]=R.bw_valid.astype(int)
X["bw_recorded_share"]={f"{st}|{r}":100*np.average(g.has_bw,weights=g.w) for (st,r),g in R.groupby(["state_name","survey_round"])}
X["bw_recorded_overall"]=100*np.average(R.has_bw,weights=R.w)
X["bw_card_share_of_recorded"]=100*np.average((R.loc[R.bw_valid,"m19a"]==1),weights=R.loc[R.bw_valid,"w"])
X["bw_recorded_by_consang"]={str(k):100*np.average(g.has_bw,weights=g.w) for k,g in R.groupby("consang")}
R["agecat"]=pd.cut(R.mat_age,[0,20,25,30,35,60],right=False,labels=["<20","20-24","25-29","30-34","35+"]).astype(str)
R["bordcat"]=pd.cut(R.bord,[0,1,2,3,100],labels=["1","2","3","4+"]).astype(str)
R["missing_bw"]=1-R.has_bw
X["missing_bw_adjRR"]=rr(svy_poisson(R,"missing_bw",["consang","agecat","bordcat","male","edu","wealth","urban","religion","caste","state_name","survey_round"]),"consang")
# characteristics by consanguinity (mothers, weighted)
c,n=W[W.consang==1],W[W.consang==0]
X["profile"]={"edu_mean":[np.average(c.v106,weights=c.w),np.average(n.v106,weights=n.w)],"wealth_mean":[np.average(c.v190,weights=c.w),np.average(n.v190,weights=n.w)],
 "muslim_pct":[100*np.average(c.religion=="Muslim",weights=c.w),100*np.average(n.religion=="Muslim",weights=n.w)],
 "rural_pct":[100*np.average(c.urban==0,weights=c.w),100*np.average(n.urban==0,weights=n.w)]}
J["extra"]=X; json.dump(J,open("results/v3_stats.json","w"),indent=1,default=float)
print(json.dumps({k:v for k,v in X.items() if k!="prevalence"},indent=1,default=lambda o:round(float(o),3))[:2500])
for k,v in T.items(): print(k,{a:round(b,2) for a,b in v.items()})
for k in ["infant","neonatal"]: print(k,"with interval:",{a:round(b,3) for a,b in J[k]["adj_plus_interval"].items()})
