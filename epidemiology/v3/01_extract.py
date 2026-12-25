import pandas as pd, pyreadstat, os, sys, gc, time
B=os.path.expanduser("~/mnt/Downloads")
rnd, kind = sys.argv[1], sys.argv[2]
F={("NFHS-4","IR"):"IAIR74DT/IAIR74FL.DTA",("NFHS-5","IR"):"IAIR7EDT/IAIR7EFL.DTA",
   ("NFHS-4","BR"):"IABR74DT/IABR74FL.DTA",("NFHS-5","BR"):"IABR7EDT/IABR7EFL.DTA"}
path=os.path.join(B,F[(rnd,kind)])
_,m=pyreadstat.read_dta(path,metadataonly=True)
lab=m.variable_value_labels["v024"]
WANT={"andhra pradesh","karnataka","kerala","tamil nadu","puducherry","telangana"}
codes={k:v for k,v in lab.items() if v.strip().lower() in WANT}
print(rnd,kind,"state codes by label:",codes,flush=True)
assert len(codes)==6
if kind=="IR":
    cols=["caseid","v001","v002","v005","v008","v011","v012","v017","v018","v019","v021","v022","v023","v024","v025","v106","v130","v190","v201","v213","v228","v231","v503","s116","s234","s310","s311","vcal_1"]
    if rnd=="NFHS-5": cols+=["s235","vcal_7"]
else:
    cols=["caseid","v024","bidx","bord","b0","b3","b4","b5","b7","b11","m18","m19","m19a"]
cols=[c for c in cols if c in m.column_names]
t=time.time(); keep=[]
for df,_ in pyreadstat.read_file_in_chunks(pyreadstat.read_dta,path,chunksize=25000,usecols=cols,apply_value_formats=False):
    keep.append(df[df.v024.isin(codes.keys())].copy())
d=pd.concat(keep); d["state_name"]=d.v024.map(lambda x: codes[x].strip().title()); d["survey_round"]=rnd
d.to_parquet(f"v3/{rnd}_{kind}.parquet") if False else d.to_pickle(f"v3/{rnd}_{kind}.pkl")
print(rnd,kind,"rows",len(d),"secs",round(time.time()-t),flush=True)
print(d.state_name.value_counts().to_dict())
