import sys, numpy as np, pandas as pd
D=sys.argv[1]
rd=lambda f,**k: pd.read_csv(f"{D}/{f}",keep_default_na=False,na_values=[""],**k)
W=rd("women_ever_married.csv"); P=rd("pregnancies_last5y.csv"); B=rd("births.csv")
print("women",len(W),"once-married",(W.v503==1).sum())
W["agegrp"]=pd.cut(W.v012,[15,20,25,30,35,40,45,50],right=False).astype(str)
out=[]
def tab(var,order=None):
    for g,lab in [(1,"B"),(0,"C")]:
        s=W[W.consang==g]
        t=s.groupby(var).w.sum()/s.w.sum()*100
        n=s.groupby(var).size()
        for k in (order or sorted(t.index)):
            out.append((var,k,lab,int(n.get(k,0)),round(float(t.get(k,0)),1)))
for v in ["agegrp","edu","wealth","urban","religion","caste","survey_round","state_name"]: tab(v)
df=pd.DataFrame(out,columns=["var","level","grp","n","wpct"])
pv=df.pivot_table(index=["var","level"],columns="grp",values=["n","wpct"]).reset_index()
pd.set_option("display.width",200); print(pv.to_string())
print("N by group",W.groupby("consang").size().to_dict())
print("weighted mean age",{g:round(np.average(s.v012,weights=s.w),1) for g,s in W.groupby("consang")})
# flow: pregnancies
print("preg total",len(P),P.ptype.value_counts().to_dict())
# births flow
b=B
print("births total",len(b))
print(" once-married",(b.v503==1).sum())
r=b[b.v503==1]
print(" 0-59 mo",(r.age_mo<60).sum()," singletons 0-59",((r.age_mo<60)&(r.twin==0)).sum()," with weight",((r.age_mo<60)&(r.twin==0)&(r.bw_valid==True)).sum() if r.bw_valid.dtype==bool else ((r.age_mo<60)&(r.twin==0)&(r.bw_valid.astype(str)=='True')).sum())
print(" 12-119 mo",((r.age_mo>=12)&(r.age_mo<120)).sum()," 1-59 mo",((r.age_mo>=1)&(r.age_mo<60)).sum())
print("bw_valid dtype",b.bw_valid.dtype,b.bw_valid.unique()[:5])
# women contributing to pregnancy file
print("women in preg file",P.caseid.astype(str).add(P.survey_round).nunique(), "women in lbw sample", B[B.in_lbw_sample==1].caseid.astype(str).add(B.survey_round).nunique())
# PSU strata
print("PSUs",W.psu.nunique(),"strata",W.strata.nunique())
