import pandas as pd, numpy as np
W=pd.read_pickle("v3/women.pkl"); B=pd.read_pickle("v3/births.pkl"); P=pd.read_pickle("v3/pregnancies.pkl")
# women: prevalence base (all ever-married women asked s310)
wc=["caseid","survey_round","state_name","v001","v002","v005","w","psu","strata","v012","v025","v106","v130","v190","v503","s116","s310","s311","ctype","consang","religion","caste","edu","wealth","urban","v228","s234","v231","v008","v011"]
W[[c for c in wc if c in W]].to_csv("export_v3/women_ever_married.csv",index=False)
# pregnancies: calendar-based, once-married, last 60 months
P["in_spont_loss_sample"]=P.ptype.isin(["live birth","miscarriage","stillbirth"]).astype(int)
P["in_any_loss_sample"]=(P.ptype!="unknown").astype(int)
P["in_stillbirth_sample"]=P.ptype.isin(["live birth","stillbirth"]).astype(int)
P["spont_loss"]=np.where(P.in_spont_loss_sample==1,(P.ptype!="live birth").astype(int),np.nan)
P.to_csv("export_v3/pregnancies_last5y.csv",index=False)
# births
rec=(B.age_mo<60)&(B.v503==1)&(B.twin==0)
B["in_lbw_sample"]=(rec&B.bw_valid).astype(int)
B["in_lbw_card_sample"]=(rec&B.bw_valid&(B.m19a==1)).astype(int)
B["in_small_size_sample"]=(rec&B.small_size.notna()).astype(int)
B["in_infant_sample"]=((B.age_mo>=12)&(B.age_mo<120)&(B.v503==1)).astype(int)
B["in_neonatal_sample"]=((B.age_mo>=1)&(B.age_mo<60)&(B.v503==1)).astype(int)
B.to_csv("export_v3/births.csv",index=False)
print("women",len(W),"| pregnancies",len(P),"| births",len(B))
print("sample sizes:",{"spont_loss":int(P.in_spont_loss_sample.sum()),"any_loss":int(P.in_any_loss_sample.sum()),"stillbirth":int(P.in_stillbirth_sample.sum()),
 "lbw":int(B.in_lbw_sample.sum()),"lbw_card":int(B.in_lbw_card_sample.sum()),"small_size":int(B.in_small_size_sample.sum()),"infant":int(B.in_infant_sample.sum()),"neonatal":int(B.in_neonatal_sample.sum())})
print("births cols:",list(B.columns)); print("preg cols:",list(P.columns))
