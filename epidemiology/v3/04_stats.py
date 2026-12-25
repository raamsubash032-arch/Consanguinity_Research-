import pandas as pd, numpy as np, json, sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"v3"); from svy import *
P=pd.read_pickle("v3/pregnancies.pkl"); B=pd.read_pickle("v3/births.pkl")
def agecat(a): return pd.cut(a,[0,20,25,30,35,60],right=False,labels=["<20","20-24","25-29","30-34","35+"]).astype(str)
for d in (P,B): d["agecat"]=agecat(d.mat_age)
P["parity"]=pd.cut(P.prior_births,[-1,0,1,2,100],labels=["0","1","2","3+"]).astype(str)
B["bordcat"]=pd.cut(B.bord,[0,1,2,3,100],labels=["1","2","3","4+"]).astype(str)
B["interval"]=np.where(B.b11.isna(),"first",pd.cut(B.b11,[0,24,36,60,1000],right=False,labels=["<24","24-35","36-59","60+"]).astype(str))
B["ctype"]=B.ctype; P["ctype"]=P.ctype
for d in (P,B): d["ctype2"]=d.ctype.replace({"Unrelated":"0Unrelated"})
BASE=["edu","wealth","urban","religion","caste","state_name","survey_round"]
samples={
 "spont_loss": (P[P.ptype.isin(["live birth","miscarriage","stillbirth"])].assign(y=lambda x:(x.ptype!="live birth").astype(int)), ["agecat","parity"]+BASE),
 "any_loss_incl_abortion": (P[P.ptype!="unknown"].assign(y=lambda x:(x.ptype!="live birth").astype(int)), ["agecat","parity"]+BASE),
 "stillbirth": (P[P.ptype.isin(["live birth","stillbirth"])].assign(y=lambda x:(x.ptype=="stillbirth").astype(int)), ["agecat","parity"]+BASE),
 "lbw": (B[(B.age_mo<60)&(B.v503==1)&(B.twin==0)&B.bw_valid].assign(y=lambda x:x.lbw.astype(int)), ["agecat","bordcat","male"]+BASE),
 "lbw_card_only": (B[(B.age_mo<60)&(B.v503==1)&(B.twin==0)&B.bw_valid&(B.m19a==1)].assign(y=lambda x:x.lbw.astype(int)), ["agecat","bordcat","male"]+BASE),
 "small_size_m18": (B[(B.age_mo<60)&(B.v503==1)&(B.twin==0)&B.small_size.notna()].assign(y=lambda x:x.small_size.astype(int)), ["agecat","bordcat","male"]+BASE),
 "infant": (B[(B.age_mo>=12)&(B.age_mo<120)&(B.v503==1)].assign(y=lambda x:x.infant_death), ["agecat","bordcat","male","twin"]+BASE),
 "neonatal": (B[(B.age_mo>=1)&(B.age_mo<60)&(B.v503==1)].assign(y=lambda x:x.neonatal_death), ["agecat","bordcat","male","twin"]+BASE),
}
TYPES=["First cousin","Second cousin","Uncle-niece","Other blood relative","Non-blood relative"]
out={}
which = sys.argv[1:] or list(samples)
for k in which:
    s,adj=samples[k]; s=s.copy(); r={}
    r["N"]=int(len(s)); r["events"]=int(s.y.sum())
    r["rates"]={}
    for g,gs in s.groupby("ctype"):
        r["rates"][g]=dict(N=int(len(gs)),events=int(gs.y.sum()),wtd=float(100*np.average(gs.y,weights=gs.w)))
    for lab,gs in [("Consanguineous",s[s.consang==1]),("Not blood-related",s[s.consang==0])]:
        r["rates"][lab]=dict(N=int(len(gs)),events=int(gs.y.sum()),wtd=float(100*np.average(gs.y,weights=gs.w)))
    r["crude"]=rr(svy_poisson(s,"y",["consang"]),"consang")
    r["adj"]=rr(svy_poisson(s,"y",["consang"]+adj),"consang")
    r["adj"]["E"]=e_value(r["adj"]["RR"]); lo,hi=r["adj"]["lo"],r["adj"]["hi"]
    r["adj"]["E_ci"]= 1.0 if (lo<=1<=hi) else e_value(lo if r["adj"]["RR"]>1 else hi)
    est=svy_poisson(s,"y",["ctype2"]+adj)
    r["type"]={t:rr(est,"ctype2_"+t) for t in TYPES if "ctype2_"+t in est}
    for t in r["type"]: r["type"][t]["events"]=int(s.loc[s.ctype==t,"y"].sum())
    q=bh([v["p"] for v in r["type"].values()])
    for (t,v),qq in zip(r["type"].items(),q): v["q_BH"]=float(qq)
    if k in ("spont_loss","lbw","infant","neonatal"):
        sub={}
        for var,levels in [("state_name",sorted(s.state_name.unique())),("agecat",["<20","20-24","25-29","30-34","35+"]),("edu",["0none","1prim","2sec","3high"])]:
            for lv in levels:
                g=s[s[var]==lv]; ev=int(g.loc[g.consang==1,"y"].sum())
                if ev<10: sub[f"{var}={lv}"]={"note":"<10 exposed events","ev_consang":ev}; continue
                a=[c for c in adj if c!=var]
                v=rr(svy_poisson(g,"y",["consang"]+a),"consang"); v["ev_consang"]=ev; sub[f"{var}={lv}"]=v
        ps=[v["p"] for v in sub.values() if "p" in v]; qs=bh(ps); i=0
        for v in sub.values():
            if "p" in v: v["q_BH"]=float(qs[i]); i+=1
        r["subgroups"]=sub
    if k=="infant":
        r["adj_plus_interval"]=rr(svy_poisson(s,"y",["consang"]+adj+["interval"]),"consang")
    if k=="neonatal":
        r["adj_plus_interval"]=rr(svy_poisson(s,"y",["consang"]+adj+["interval"]),"consang")
    out[k]=r
    print(k,"N",r["N"],"ev",r["events"],"crude",{a:round(b,3) for a,b in r["crude"].items()},"adj",{a:round(b,3) for a,b in r["adj"].items()},flush=True)
import os
fn="results/v3_stats.json"; prev=json.load(open(fn)) if os.path.exists(fn) else {}
prev.update(out); json.dump(prev,open(fn,"w"),indent=1,default=float)
