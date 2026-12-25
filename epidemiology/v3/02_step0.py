import pandas as pd, numpy as np
rows=[]
for r in ["NFHS-4","NFHS-5"]:
    ir=pd.read_pickle(f"v3/{r}_IR.pkl"); br=pd.read_pickle(f"v3/{r}_BR.pkl")
    for st in sorted(ir.state_name.unique()):
        i=ir[ir.state_name==st]; b=br[br.state_name==st]
        rows.append(dict(round=r,state=st,women=len(i),asked_s310=int(i.s310.notna().sum()),
            ever_married=int((i.v503.notna()).sum()), mothers=int(b.caseid.nunique()), births=len(b),
            consang_unwt=round(100*(i.s311.isin([1,2,3,4,5])).sum()/i.s310.notna().sum(),2),
            consang_wtd=round(100*np.average(i.s311.isin([1,2,3,4,5])[i.s310.notna()], weights=i.v005[i.s310.notna()]),2)))
T=pd.DataFrame(rows); print(T.to_string(index=False))
T.to_csv("v3/step0_table.csv",index=False)
for r in ["NFHS-4","NFHS-5"]:
    ir=pd.read_pickle(f"v3/{r}_IR.pkl")
    print(r,"s310 dist:",ir.s310.value_counts(dropna=False).to_dict(),"| s311 dist:",ir.s311.value_counts(dropna=False).to_dict())
    print(r,"s310 missing by v503:",ir.groupby(ir.v503.fillna(-1)).s310.apply(lambda s:s.isna().mean()).round(3).to_dict())
    print(r,"v228:",ir.v228.value_counts(dropna=False).to_dict(),"s234:",ir.s234.value_counts(dropna=False).to_dict())
    print(r,"calendar length v019 dist top:",ir.v019.value_counts().head(3).to_dict(), "v017 range", ir.v017.min(), ir.v017.max())
    chars=pd.Series(list("".join(ir.vcal_1.dropna().astype(str).head(20000)))).value_counts()
    print(r,"vcal_1 chars:",chars.to_dict())
    if "vcal_7" in ir:
        c7=pd.Series(list("".join(ir.vcal_7.dropna().astype(str).head(40000)))).value_counts()
        print(r,"vcal_7 chars:",c7.to_dict())
