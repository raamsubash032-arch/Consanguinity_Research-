import pyreadstat, os, re
B=os.path.expanduser("~/mnt/Downloads")
pat=re.compile(r"terminat|miscarr|abort|still|calendar|caste|tribe|religion|pregnan.*(outcome|end|result)|outcome of|loss", re.I)
for lab,ir,br in [("NFHS-4","IAIR74DT/IAIR74FL.DTA","IABR74DT/IABR74FL.DTA"),("NFHS-5","IAIR7EDT/IAIR7EFL.DTA","IABR7EDT/IABR7EFL.DTA")]:
    _,m=pyreadstat.read_dta(os.path.join(B,ir),metadataonly=True)
    print("=====",lab,"IR ncols",len(m.column_names))
    L=m.column_names_to_labels
    for c in m.column_names:
        lb=L.get(c) or ""
        if pat.search(lb) or c in ("v228","v130","vcal_1","v018","v019","s310","s311","v022","v023","v021"):
            vl=m.variable_value_labels.get(c,{})
            print(f"  {c:10s} | {lb[:70]:70s} | {dict(list(vl.items())[:12])}")
    print("  missing_ranges s310/s311:", {k:v for k,v in getattr(m,'missing_ranges',{}).items() if k in('s310','s311')}, {k:v for k,v in getattr(m,'missing_user_values',{}).items() if k in('s310','s311')})
    _,mb=pyreadstat.read_dta(os.path.join(B,br),metadataonly=True)
    Lb=mb.column_names_to_labels
    print("  BR:", {c:Lb.get(c) for c in ["b4","b11","m18","m19","m19a","b0","b7","b3","bord"] if c in mb.column_names})
    print("  BR m18 labels:", mb.variable_value_labels.get("m18"), " m19a:", mb.variable_value_labels.get("m19a"))
