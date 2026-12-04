import json,re
nb=json.load(open("BDE_ML_clean.ipynb"))
pat=re.compile(r"(def .*feat|def .*frag|def .*bde|BRICS|FragmentOnBonds|RWMol|GetBondWithIdx|AddHs|RemoveHs|solvent|hstack|np\.concatenate|GetMorganFingerprint|GetFingerprint)",re.I)
for i,c in enumerate(nb["cells"]):
    if c["cell_type"]!="code": continue
    s="".join(c["source"])
    if pat.search(s):
        print(f"########## cell {i} ##########")
        print(s[:2600])
        print()
