import pandas as pd, numpy as np, sys, json, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"v3"); from svy import *
P=pd.read_pickle("v3/pregnancies.pkl")
s=P[P.ptype.isin(["live birth","miscarriage","stillbirth"])].copy(); s["y"]=(s.ptype!="live birth").astype(int)
s["agecat"]=pd.cut(s.mat_age,[0,20,25,30,35,60],right=False,labels=["<20","20-24","25-29","30-34","35+"]).astype(str)
s["parity"]=pd.cut(s.prior_births,[-1,0,1,2,100],labels=["0","1","2","3+"]).astype(str)
ADJ=["agecat","parity","edu","wealth","urban","religion","caste","state_name","survey_round"]
out={"crude":rr(svy_poisson(s,"y",["consang"]),"consang")}
for c in ADJ: out["+"+c]=rr(svy_poisson(s,"y",["consang",c]),"consang")
for c in ADJ: out["full-"+c]=rr(svy_poisson(s,"y",["consang"]+[a for a in ADJ if a!=c]),"consang")
out["full"]=rr(svy_poisson(s,"y",["consang"]+ADJ),"consang")
for k,v in out.items(): print(f"{k:22s} RR={v['RR']:.4f} ({v['lo']:.3f}-{v['hi']:.3f}) p={v['p']:.4f}")
# distributions behind the change
def wm(g,c): return float(np.average(g[c],weights=g.w))
for lab,g in [("consang",s[s.consang==1]),("not",s[s.consang==0])]:
    print(lab,"mean mat age",round(wm(g,"mat_age"),2),"mean prior births",round(wm(g,"prior_births"),2),
          "share Muslim",round(100*np.average(g.religion=="Muslim",weights=g.w),1),"share Kerala",round(100*np.average(g.state_name=="Kerala",weights=g.w),1))
for c in ["agecat","parity"]:
    print(c,"loss rate %:",{k:round(100*np.average(g.y,weights=g.w),2) for k,g in s.groupby(c)})
json.dump(out,open("results/v3_loss_adjustment.json","w"),indent=1)
J=json.load(open("results/v3_stats.json"))
print("exact p: spont",J["spont_loss"]["adj"]["p"],"lbw",J["lbw"]["adj"]["p"])
for k in ["infant","neonatal"]: print(k,"crude",J[k]["crude"],"adj",J[k]["adj"])
