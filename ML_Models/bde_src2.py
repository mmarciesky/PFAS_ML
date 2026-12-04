import json,re
nb=json.load(open("BDE_ML_clean.ipynb"))
pat=re.compile(r"(Frag1_SMILES|Frag2_SMILES).*(fp|fingerprint|Morgan)|def featur|def build_X|X_dev|np\.hstack|GetMorganGenerator|ConvertToNumpyArray|solvent_oh|OneHot",re.I)
hits=0
for i,c in enumerate(nb["cells"]):
    if c["cell_type"]!="code": continue
    s="".join(c["source"])
    if pat.search(s):
        hits+=1
        print(f"########## cell {i} ##########")
        print(s[:3000]); print()
        if hits>=4: break
print("---- also: any cell mentioning 6147 or three fingerprints ----")
for i,c in enumerate(nb["cells"]):
    s="".join(c["source"])
    if "6147" in s or "4099" in s or re.search(r"2048\s*\*\s*3",s):
        print(f"cell {i}: {s[:800]}")
