"""AUDIT 5: split integrity for every campaign26 unit that has results.
 - train/test disjoint by exact SMILES, RDKit canonical SMILES, InChIKey
 - cluster_out: are whole Butina clusters held out?
 - loso: is an entire head group held out, and is that head group really that
   chemical family (FTS contamination check)?
"""
import os, sys, glob, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")

R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
C26 = os.path.join(R, "campaign26")
OUT = os.path.join(R, "audit27")
sys.path.insert(0, C26)
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "lib"))
sys.path.insert(0, os.path.join(R, "claude_overnight"))
import lib26 as L
import gnn_run  # noqa: F401 -- sets the data-directory env vars (as run_classical.py does)
import endpoints as EP
import protocol as P

units = sorted({os.path.basename(p).split("__classical")[0].split("__gnn")[0]
                for p in glob.glob(os.path.join(C26, "results", "*__*.csv"))})
print("units with results:", units)

def canon(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None

def ikey(s):
    m = Chem.MolFromSmiles(s)
    try:
        return MolToInchiKey(m) if m else None
    except Exception:
        return None

rows = []
for uid in units:
    ep, mode, param = uid.split("__")
    try:
        spec = EP.ENDPOINTS[ep]
        tr, te, desc = L.build_split(ep, spec, mode, param)
        df = L.load_pooled(ep, spec)
    except Exception as e:
        rows.append(dict(uid=uid, note="could not rebuild: %r" % e)); continue
    s_tr = [str(x) for x in df.smiles.to_numpy()[tr]]
    s_te = [str(x) for x in df.smiles.to_numpy()[te]]
    c_tr, c_te = {canon(x) for x in s_tr}, {canon(x) for x in s_te}
    k_tr, k_te = {ikey(x) for x in s_tr}, {ikey(x) for x in s_te}
    c_tr.discard(None); c_te.discard(None); k_tr.discard(None); k_te.discard(None)
    rec = dict(uid=uid, n_train=len(tr), n_test=len(te),
               overlap_exact=len(set(s_tr) & set(s_te)),
               overlap_canonical=len(c_tr & c_te),
               overlap_inchikey=len(k_tr & k_te))
    if mode == "cluster_out":
        cid = L.clusters_for(ep, list(df.smiles))
        ctr, cte = set(cid[tr].tolist()), set(cid[te].tolist())
        rec.update(n_clusters=len(set(cid.tolist())),
                   clusters_split_across=len(ctr & cte),
                   whole_clusters_held_out=(len(ctr & cte) == 0))
    if mode == "loso":
        hg = df.head_group.to_numpy()
        rec.update(test_all_target_family=bool((hg[te] == param).all()),
                   train_contains_target_family=int((hg[tr] == param).sum()),
                   family_members_total=int((hg == param).sum()))
        nF = np.array([sum(1 for a in Chem.MolFromSmiles(s).GetAtoms()
                           if a.GetSymbol() == "F")
                       if Chem.MolFromSmiles(s) else -1 for s in s_te])
        rec.update(test_zero_fluorine=int((nF == 0).sum()))
    rows.append(rec)

t = pd.DataFrame(rows)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
print("\n=== SPLIT INTEGRITY")
print(t.to_string(index=False))
t.to_csv(os.path.join(OUT, "A5_split_integrity.csv"), index=False)

print("\n" + "=" * 78)
print("FTS SMARTS contamination: how many 'FTS' molecules contain NO fluorine?")
print("=" * 78)
cc = []
for ep in ("melting_point", "acute_oral_ld50", "boiling_point", "water_solubility",
           "vapour_pressure"):
    try:
        df = L.load_pooled(ep, EP.ENDPOINTS[ep])
    except Exception as e:
        cc.append(dict(endpoint=ep, note=repr(e)[:60])); continue
    hg = df.head_group.to_numpy()
    for fam in ("FTS", "FTOH", "PFCA", "PFSA", "PFECA", "FOSA"):
        m = hg == fam
        if not m.sum():
            continue
        smis = [str(x) for x in df.smiles.to_numpy()[m]]
        nF = []
        for s in smis:
            mol = Chem.MolFromSmiles(s)
            nF.append(sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "F")
                      if mol else -1)
        nF = np.array(nF)
        cc.append(dict(endpoint=ep, family=fam, n=int(m.sum()),
                       n_zero_fluorine=int((nF == 0).sum()),
                       pct_zero_F=round(100 * (nF == 0).mean(), 1),
                       example_zeroF=next((s for s, f in zip(smis, nF) if f == 0), "")))
c = pd.DataFrame(cc)
print(c.to_string(index=False))
c.to_csv(os.path.join(OUT, "A5_fts_contamination.csv"), index=False)
