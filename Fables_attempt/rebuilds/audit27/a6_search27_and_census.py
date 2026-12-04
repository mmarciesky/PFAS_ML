"""AUDIT 6: (a) verify LEAKAGE_CENSUS.csv from raw data for 2 endpoints;
(b) search27 like-for-like: is search27's shipped test set the SAME rows as the
    baseline / campaign26 one? (PREFLIGHT.csv expects different feature-cache
    hashes for 4 endpoints, which would mean a different row list.)"""
import os, sys, hashlib, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
OUT = os.path.join(R, "audit27")
for p in (os.path.join(R, "search27"), os.path.join(R, "campaign26"), R,
          os.path.join(R, "lib"), os.path.join(R, "claude_overnight")):
    sys.path.insert(0, p)
import lib26 as L
import gnn_run  # sets data dirs
import endpoints as EP, datasets as DS, protocol as P
import best_models as BM

def h16(smiles):
    return hashlib.sha256("\n".join(map(str, smiles)).encode()).hexdigest()[:16]

print("=" * 78)
print("A. LEAKAGE_CENSUS.csv verified from raw data")
print("=" * 78)
cen = pd.read_csv(os.path.join(R, "baseline", "LEAKAGE_CENSUS.csv"))
print("endpoints with leak_ikey_records == 0:",
      int((cen.leak_ikey_records == 0).sum()), "of", len(cen))
print(" ->", ", ".join(cen[cen.leak_ikey_records == 0].endpoint))
rows = []
for ep in ("acute_oral_ld50", "boiling_point", "ppb_rat", "melting_point"):
    df = DS.load(ep, EP.ENDPOINTS[ep])
    ycol = "y" if "y" in df.columns else df.columns[1]
    df = df[df[ycol].notna() & df.smiles.notna()].copy()
    df, origin = BM.ensure_split(df)
    tr = [str(s) for s in df[df.split == "train"].smiles]
    te = [str(s) for s in df[df.split == "test"].smiles]
    def ck(s):
        m = Chem.MolFromSmiles(s); return Chem.MolToSmiles(m) if m else None
    def ik(s):
        m = Chem.MolFromSmiles(s)
        try: return MolToInchiKey(m) if m else None
        except Exception: return None
    trs, tes = set(tr), set(te)
    ctr = {ck(s) for s in tr} - {None}
    ktr = {ik(s) for s in tr} - {None}
    lex = sum(1 for s in te if s in trs)
    lcn = sum(1 for s in te if ck(s) in ctr)
    lik = sum(1 for s in te if ik(s) in ktr)
    c = cen[cen.endpoint == ep].iloc[0]
    rows.append(dict(endpoint=ep, n_train=len(tr), n_test=len(te),
                     my_exact=lex, csv_exact=int(c.leak_exact_records),
                     my_canon=lcn, csv_canon=int(c.leak_canon_records),
                     my_ikey=lik, csv_ikey=int(c.leak_ikey_records),
                     match=bool(lex == c.leak_exact_records and
                                lcn == c.leak_canon_records and
                                lik == c.leak_ikey_records)))
t = pd.DataFrame(rows)
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40)
print(t.to_string(index=False))
t.to_csv(os.path.join(OUT, "A6_leakage_census_recheck.csv"), index=False)

print("\n" + "=" * 78)
print("B. search27 like-for-like: same test rows as baseline/campaign26?")
print("=" * 78)
import lib27 as L27
pf = pd.read_csv(os.path.join(R, "search27", "results", "PREFLIGHT.csv"))
recs = []
for _, r in pf.iterrows():
    ep = r.endpoint
    try:
        tr27, te27, o27 = L27.load_split(ep)
    except Exception as e:
        recs.append(dict(endpoint=ep, note=repr(e)[:70])); continue
    s27 = [str(x) for x in te27.smiles]
    rec = dict(endpoint=ep, n_test_27=len(s27), n_test_preflight=int(r.n_test),
               hash_27=h16(s27),
               hash_preflight=str(r.dft_test_path).split("_")[-1].replace(".parquet", ""),
               dft_test_cached=bool(r.dft_test_cached))
    # compare against the rows the baseline actually scored
    bp = os.path.join(R, "baseline", "results", "%s_baseline_preds.npz" % ep)
    if os.path.exists(bp):
        z = np.load(bp, allow_pickle=True)
        sb = [str(x) for x in z["smiles"]]
        rec.update(n_test_baseline=len(sb),
                   same_order_as_baseline=(s27 == sb),
                   same_set_as_baseline=(sorted(s27) == sorted(sb)),
                   hash_baseline=h16(sb))
    recs.append(rec)
s = pd.DataFrame(recs)
print(s.to_string(index=False))
s.to_csv(os.path.join(OUT, "A6_search27_rowcheck.csv"), index=False)
print("\nhash_27 == hash_preflight for all rows:",
      bool((s.hash_27 == s.hash_preflight).all()) if "hash_27" in s else "n/a")
if "same_order_as_baseline" in s:
    print("search27 test rows identical (order) to baseline for:",
          int(s.same_order_as_baseline.fillna(False).sum()), "of",
          int(s.same_order_as_baseline.notna().sum()))
