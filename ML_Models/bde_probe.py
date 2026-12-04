import pickle
for f in ["xgboost_bde_model_optimized.pkl","xgboost_bde_model_parent_holdout.pkl"]:
    try:
        m=pickle.load(open(f,"rb"))
        print(f, type(m).__name__, "n_features_in_ =", getattr(m,"n_features_in_","?"))
        b=getattr(m,"get_booster",None)
        if b:
            names=b().feature_names
            print("   feature_names:", (names[:40] if names else None))
            print("   n_names:", len(names) if names else 0)
    except Exception as e: print(f,"FAIL",type(e).__name__,e)
