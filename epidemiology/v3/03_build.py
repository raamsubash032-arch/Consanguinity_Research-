import pandas as pd, numpy as np, json
NAT_N={"NFHS-4":699686,"NFHS-5":724115}   # national women interviewed (v005 normalised to this)
REL={1:"Hindu",2:"Muslim",3:"Christian"}
CASTE={1:"SC",2:"ST",3:"OBC",4:"None"}
W=[]
for r in ["NFHS-4","NFHS-5"]:
    d=pd.read_pickle(f"v3/{r}_IR.pkl")
    d=d[d.s310.notna()].copy()
    d["w"]=d.v005/NAT_N[r]                      # each round's total weight = its share of the national population
    d["psu"]=r+"_"+d.v021.astype(int).astype(str); d["strata"]=r+"_"+d.v022.astype(int).astype(str)
    W.append(d)
W=pd.concat(W,ignore_index=True)
def ctype(row):
    if row.s310==0: return "Unrelated"
    return {1:"First cousin",2:"First cousin",3:"Second cousin",4:"Uncle-niece",5:"Other blood relative",6:"Non-blood relative",7:"Non-blood relative"}.get(row.s311,"Unrelated")
W["ctype"]=W.apply(ctype,axis=1)
W["consang"]=W.ctype.isin(["First cousin","Second cousin","Uncle-niece","Other blood relative"]).astype(int)
W["religion"]=W.v130.map(REL).fillna("Other")
W["caste"]=W.s116.map(CASTE).fillna("Unknown")
W["edu"]=W.v106.map({0:"0none",1:"1prim",2:"2sec",3:"3high"}); W["wealth"]=W.v190.astype(int).astype(str); W["urban"]=(W.v025==1).astype(int)
W.drop(columns=["vcal_1"]+(["vcal_7"] if "vcal_7" in W else [])).to_pickle("v3/women.pkl")
# ---- births ----
BR=pd.concat([pd.read_pickle(f"v3/{r}_BR.pkl") for r in ["NFHS-4","NFHS-5"]],ignore_index=True)
keep=["caseid","survey_round","v008","v011","v503","w","psu","strata","ctype","consang","religion","caste","edu","wealth","urban","state_name"]
B=BR.drop(columns=["state_name","v024"]).merge(W[keep],on=["caseid","survey_round"],how="inner")
B["age_mo"]=B.v008-B.b3; B["mat_age"]=(B.b3-B.v011)/12
B["male"]=(B.b4==1).astype(int); B["twin"]=(B.b0>0).astype(int)
B["infant_death"]=((B.b5==0)&(B.b7<12)).astype(int); B["neonatal_death"]=((B.b5==0)&(B.b7==0)).astype(int)
B["bw_valid"]=(B.m19<9000)
B["lbw"]=np.where(B.bw_valid,(B.m19<2500).astype(float),np.nan)
B["small_size"]=np.where(B.m18.isin([1,2,3,4,5]),B.m18.isin([4,5]).astype(float),np.nan)
B.to_pickle("v3/births.pkl")
# ---- pregnancies from calendar (last 60 months, ending B or T) ----
P=[]
for r in ["NFHS-4","NFHS-5"]:
    d=pd.read_pickle(f"v3/{r}_IR.pkl"); d=d[d.s310.notna()&(d.v503==1)]
    for row in d[["caseid","v008","v018","vcal_1","v231","s234"]].itertuples(index=False):
        cal=row.vcal_1
        if not isinstance(cal,str) or pd.isna(row.v018) or row.v018==0: continue
        s=int(row.v018)
        for j in range(s, min(s+60, len(cal)+1)):
            c=cal[j-1]
            if c in "BT":
                cmc=int(row.v008)-(j-s)
                typ="live birth" if c=="B" else ({1:"miscarriage",2:"abortion",3:"stillbirth"}.get(row.s234,"unknown") if (not pd.isna(row.v231) and int(row.v231)==cmc) else "unknown")
                P.append((row.caseid,r,cmc,j-s,typ))
P=pd.DataFrame(P,columns=["caseid","survey_round","cmc_end","mo_before","ptype"])
P=P.merge(W[keep+["v012"]],on=["caseid","survey_round"],how="inner")
P["mat_age"]=(P.cmc_end-P.v011)/12
bb=BR[["caseid","survey_round","b3"]]
pr=P[["caseid","survey_round","cmc_end"]].reset_index().merge(bb,on=["caseid","survey_round"],how="left")
P["prior_births"]=pr[pr.b3<pr.cmc_end].groupby("index").size().reindex(P.index).fillna(0).astype(int)
P.to_pickle("v3/pregnancies.pkl")
print("women",len(W)); print("births",len(B)); print("pregnancies",len(P)); print(P.groupby(["survey_round","ptype"]).size().unstack(fill_value=0))
