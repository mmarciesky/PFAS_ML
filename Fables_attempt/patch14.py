P = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\graph_features.py"
s = open(P, encoding="utf-8").read()
old = """from pfas_dft_features import (
    MODELS, _canon_with_H, _enumerate_bonds, _fp_smi,
    predict_dft_scalars, predict_bde_scalars,
)"""
new = """from pfas_dft_features import (
    MODELS, _canon_with_H, _enumerate_bonds, _fp_smi, _softmin,
    predict_dft_scalars, predict_bde_scalars,
)"""
assert s.count(old) == 1, s.count(old)
open(P, "w", encoding="utf-8").write(s.replace(old, new))
print("graph_features.py: _softmin imported")
