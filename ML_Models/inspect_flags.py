import json,pickle,glob,os
for t in ["dipole_moment","homo_lumo_gap","oxidation_potential","reduction_potential"]:
    f=t+"_metadata.json"
    if not os.path.exists(f): print(f"-- {t}: no metadata"); continue
    j=json.load(open(f))
    ti=j.get("training_info",{})
    print(f"=== {j.get('target',t)} ===")
    print("   model:",ti.get("model"),"| n:",ti.get("n_dev_samples"),"| feat:",ti.get("feature_type"))
    for k in ("species","protonation","solvent","phase","level_of_theory","categorical","flags","descriptors","notes"):
        if k in ti: print(f"   {k}: {ti[k]}")
    c=j.get("confidence",{})
    if c: print("   domain_threshold:",c.get("domain_threshold"),"| conformal90:",c.get("conformal_quantile_90"))
    for k,v in j.items():
        if k not in ("target","training_info","confidence","hyperparameters"): print(f"   [{k}]: {str(v)[:120]}")
    e=t+"_encoders.pkl"
    if os.path.exists(e):
        enc=pickle.load(open(e,"rb"))
        print("   encoders:",type(enc).__name__)
        if isinstance(enc,dict):
            for k,v in enc.items():
                cls=getattr(v,"classes_",None)
                print(f"      {k}: {list(cls) if cls is not None else type(v).__name__}")
    print()
