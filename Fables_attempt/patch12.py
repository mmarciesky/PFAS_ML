P = r"C:\Users\nateb\Documents\ML\Fables_attempt\overlap.py"
s = open(P, encoding="utf-8").read()
old = 'os.environ.setdefault("PFAS_MODELS", r"C:\\Users\\nateb\\Documents\\ML\\ML_Models")'
new = '''os.environ.setdefault("PFAS_MODELS", r"C:\\Users\\nateb\\Documents\\ML\\ML_Models")
_ED = r"C:\\Users\\nateb\\Documents\\ML\\Fables_attempt"
os.environ.setdefault("OPERA_DIR", os.path.join(_ED, "stage", "opera"))
os.environ.setdefault("FANG_DIR", os.path.join(_ED, "stage", "adme"))
os.environ.setdefault("NICEATM_DIR", os.path.join(_ED, "endpoint_data", "T1_bio_acute_oral_LD50", "data"))
os.environ.setdefault("THYROID_DIR", os.path.join(_ED, "endpoint_data", "T1_bio_thyroid_in_vitro", "data"))
os.environ.setdefault("HODNE_DIR", os.path.join(_ED, "endpoint_data", "T1_env_radiative_efficiency_GWP", "data"))'''
assert s.count(old) == 1
open(P, "w", encoding="utf-8").write(s.replace(old, new))
print("overlap.py: env vars added")
