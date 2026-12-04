"""AUDIT 4: (a) did either agent use main_table.csv's broken `headgroup`?
(b) independent spot-check of lib/protocol.py's SMARTS classifier."""
import os, sys, numpy as np, pandas as pd
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
sys.path.insert(0, os.path.join(R, "lib"))
import protocol as P
OUT = os.path.join(R, "audit27")

print("=" * 78)
print("A. main_table.csv headgroup column: is it as bad as claimed?")
print("=" * 78)
mt = pd.read_csv(r"C:\Users\nateb\Documents\ML\Data\main_table.csv", low_memory=False)
print("rows:", len(mt), " has 'headgroup':", "headgroup" in mt.columns)
sm = [c for c in mt.columns if "smile" in c.lower()]
print("smiles-ish cols:", sm)
if "headgroup" in mt.columns and sm:
    s = sm[0]
    d = mt[[s, "headgroup"]].dropna().drop_duplicates(subset=[s])
    print("unique parent molecules with smiles+headgroup:", len(d))
    mine = P.family_labels(list(d[s]))
    d = d.assign(protocol_class=mine)
    print("\ntable `headgroup` value counts:\n", d.headgroup.value_counts().to_string())
    print("\nprotocol SMARTS class value counts:\n",
          d.protocol_class.value_counts().to_string())
    print("\ncrosstab (rows=table headgroup, cols=protocol):")
    print(pd.crosstab(d.headgroup, d.protocol_class).to_string())
    d.to_csv(os.path.join(OUT, "A4_headgroup_vs_protocol.csv"), index=False)

print("\n" + "=" * 78)
print("B. SMARTS classifier spot-check on known structures")
print("=" * 78)
CASES = [
    ("PFOA",            "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "PFCA"),
    ("PFOA anion",      "[O-]C(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "PFCA"),
    ("PFBA",            "OC(=O)C(F)(F)C(F)(F)C(F)(F)F", "PFCA"),
    ("PFOS",            "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "PFSA"),
    ("PFBS",            "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)F", "PFSA"),
    ("GenX / HFPO-DA",  "OC(=O)C(F)(OC(F)(F)C(F)(F)C(F)(F)F)C(F)(F)F", "PFECA"),
    ("ADONA",           "OC(=O)C(F)(F)OC(F)(F)C(F)(F)OC(F)(F)C(F)(F)C(F)(F)F", "PFECA"),
    ("6:2 FTS",         "OS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "FTS"),
    ("4:2 FTS",         "OS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "FTS"),
    ("8:2 FTOH",        "OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "FTOH"),
    ("6:2 FTOH",        "OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "FTOH"),
    ("FOSA (PFOSA)",    "NS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "FOSA"),
    ("N-EtFOSA",        "CCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "FOSA"),
    ("PFHxA",           "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "PFCA"),
    ("HFPO-TA",         "OC(=O)C(F)(OC(F)(C(F)(F)F)OC(F)(F)C(F)(F)F)C(F)(F)F", "PFECA"),
    # ---- adversarial: NON-fluorinated molecules that must NOT get a PFAS class
    ("ethanesulfonic acid",  "OS(=O)(=O)CC", "non_fluorinated"),
    ("1-butanesulfonic acid","OS(=O)(=O)CCCC", "non_fluorinated"),
    ("taurine",              "NCCS(=O)(=O)O", "non_fluorinated"),
    ("MES-like alkyl sulf.", "OS(=O)(=O)CCCCCCCCCCCC", "non_fluorinated"),
    ("1-butanol",            "OCCCC", "non_fluorinated"),
    ("benzoic acid",         "OC(=O)c1ccccc1", "non_fluorinated"),
    ("methanesulfonic acid", "OS(=O)(=O)C", "non_fluorinated"),
    ("4-F-benzenesulfonic",  "OS(=O)(=O)c1ccc(F)cc1", "fluorinated_other"),
]
rows = []
for name, smi, expect in CASES:
    got = P.head_group(smi)
    rows.append(dict(name=name, expected=expect, got=got,
                     ok=(got == expect), smiles=smi))
t = pd.DataFrame(rows)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
print(t[["name", "expected", "got", "ok"]].to_string(index=False))
print("\npass %d / %d" % (t.ok.sum(), len(t)))
print("\nFAILURES:")
print(t[~t.ok][["name", "expected", "got", "smiles"]].to_string(index=False)
      if (~t.ok).any() else "  none")
t.to_csv(os.path.join(OUT, "A4_classifier_spotcheck.csv"), index=False)
