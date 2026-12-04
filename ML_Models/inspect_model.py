import pickle,numpy as np
m=pickle.load(open("logKaw_model.pkl","rb"))
print("model obj:",type(m))
if isinstance(m,dict):
    for k,v in m.items(): print("  key:",k,"->",type(v))
else:
    print("  attrs:",[a for a in ("coef_","intercept_","n_features_in_","feature_names_in_","alpha","steps") if hasattr(m,a)])
    if hasattr(m,"n_features_in_"): print("  n_features_in_:",m.n_features_in_)
    if hasattr(m,"coef_"): print("  coef_ shape:",np.asarray(m.coef_).shape)
    if hasattr(m,"steps"): print("  pipeline steps:",[(n,type(s)) for n,s in m.steps])
    if hasattr(m,"feature_names_in_"): print("  feature_names_in_[:15]:",list(m.feature_names_in_)[:15])
e=pickle.load(open("logKaw_encoders.pkl","rb"))
print("\nencoders obj:",type(e))
if isinstance(e,dict):
    for k,v in e.items():
        print("  key:",k,"->",type(v))
        if hasattr(v,"mean_"): print("     mean_ shape",np.asarray(v.mean_).shape)
        if hasattr(v,"classes_"): print("     classes_",list(v.classes_)[:12])
else: print("  repr:",repr(e)[:400])
