"""Fix the 10 endpoints that did not run.

1. Eight ORDER keys were spelled with the wrong case / wording and raised
   KeyError instantly.
2. thyroid_in_vitro and radiative_efficiency ship NO split (train=0, test=0),
   so gnn_run skipped them. Mirror what the notebooks' Section A already does:
   make a split and label it clearly as ours, not anybody's published one.
   Radiative efficiency gets leave-family-out, which is the honest choice given
   the 14 chemical families; everything else gets random 75/25 at seed 0.
"""
# ---- 1. ORDER keys ---------------------------------------------------------
P = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\run_all_gnn.py"
s = open(P, encoding="utf-8").read()
FIX = {
    '("acute_oral_LD50", 3)':              '("acute_oral_ld50", 3)',
    '("HLM_clearance", 3)':                '("hlm_clearance", 3)',
    '("RLM_clearance", 3)':                '("rlm_clearance", 3)',
    '("plasma_protein_binding_human", 3)': '("ppb_human", 3)',
    '("plasma_protein_binding_rat", 3)':   '("ppb_rat", 3)',
    '("MDR1_efflux", 3)':                  '("mdr1_efflux", 3)',
    '("solubility_pH68", 3)':              '("solubility_ph68", 3)',
    '("atmospheric_OH_rate", 3)':          '("atmospheric_oh_rate", 3)',
}
n = 0
for a, b in FIX.items():
    if a in s:
        s = s.replace(a, b); n += 1
open(P, "w", encoding="utf-8").write(s)
print(f"run_all_gnn.py: corrected {n} endpoint keys")

# ---- 2. split fallback in gnn_run ------------------------------------------
P2 = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\gnn_run.py"
t = open(P2, encoding="utf-8").read()
old = '''    df = DS.load(key, spec)
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    if len(te) < 10:
        print(f"  shipped split unusable (train={len(tr)} test={len(te)}); skipping")
        return None'''
new = '''    df = DS.load(key, spec)
    split_origin = "shipped"
    if (df.split == "train").sum() == 0:
        # No split ships with this dataset. Make one and SAY SO - the numbers are
        # ours and are not comparable to any published figure. Same logic as the
        # notebooks' Section A.
        from sklearn.model_selection import train_test_split as _tts
        from sklearn.model_selection import GroupShuffleSplit
        if "family" in df.columns and df.family.nunique() > 3:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
            itr, ite = next(gss.split(df, groups=df.family))
            split_origin = f"OURS: leave-family-out over {df.family.nunique()} families"
        else:
            itr, ite = _tts(np.arange(len(df)), test_size=0.25, random_state=0)
            split_origin = "OURS: random 75/25, seed 0"
        df.loc[df.index[itr], "split"] = "train"
        df.loc[df.index[ite], "split"] = "test"
        print(f"  NO SHIPPED SPLIT -> {split_origin}")

    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)

    # exact-SMILES leakage check, as the notebooks do
    _leak = set(tr.smiles) & set(te.smiles)
    if _leak:
        print(f"  dropping {len(_leak)} leaked SMILES from TEST before scoring")
        te = te[~te.smiles.isin(_leak)].reset_index(drop=True)

    if len(te) < 10:
        print(f"  split unusable (train={len(tr)} test={len(te)}); skipping")
        return None'''
assert t.count(old) == 1, f"split marker count={t.count(old)}"
t = t.replace(old, new)

# record the split origin in the results so it cannot be mistaken for published
old2 = '''    allt = pd.concat(out_rows, ignore_index=True)
    allt.insert(0, "endpoint", key)'''
new2 = '''    allt = pd.concat(out_rows, ignore_index=True)
    allt.insert(0, "endpoint", key)
    allt["split_origin"] = split_origin'''
assert t.count(old2) == 1
t = t.replace(old2, new2)
open(P2, "w", encoding="utf-8").write(t)
print("gnn_run.py: split fallback + leakage check + split_origin column")
