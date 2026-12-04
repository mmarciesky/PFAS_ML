import pickle,json,numpy as np
for t in ["dipole_moment","homo_lumo_gap","oxidation_potential","reduction_potential"]:
    enc=pickle.load(open(t+"_encoders.pkl","rb"))
    print(f"=== {t} ===")
    for k,v in enc.items():
        cats=getattr(v,"categories_",None)
        if cats is not None:
            for arr in cats: print(f"   {k}: {list(arr)}")
        elif k=="descriptor_set": print(f"   descriptor_set: {v}")
        elif k in ("descriptor_cols","scalar_cols"): print(f"   {k}: {len(v)} cols, first 6 {list(v)[:6]}")
    m=pickle.load(open(t+"_model.pkl","rb"))
    print(f"   model: {type(m).__name__}", "| n_features_in_:", getattr(m,"n_features_in_","?"))
    print()
