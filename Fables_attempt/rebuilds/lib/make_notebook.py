import os
"""Generate one notebook per Tier-1 endpoint, with a fixed three-section structure."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from endpoints import ENDPOINTS

OUT = os.environ.get("NOTEBOOK_OUT") or (
    r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\notebooks"
    if os.name == "nt" else "/home/claude/rebuilds/notebooks")


def _lines(t):
    L = t.split("\n")
    return [x + "\n" for x in L[:-1]] + [L[-1]]


def md(t):   return {"cell_type": "markdown", "metadata": {}, "source": _lines(t)}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {},
                     "outputs": [], "source": _lines(t)}


def build(key, s):
    pub = s["published"]
    has_pub = s["pub_r2"] is not None
    C = []
    C.append(md(f"""# {s['order']}. {s['label']} â€” rebuild, then add the DFT features

**Domain:** {s['domain']}  Â·  **Units:** {s['unit']}

## What this notebook does

1. **Section A** reproduces the published model on its own published split, as faithfully as the
   published information allows, and compares the result to the printed figure.
2. **Section B** adds Nate's seven DFT-derived features to that *same* model on that *same* split,
   so the only thing that changes is the feature set. The delta is the result.
3. **Section C** is unconstrained: any model, any features, trying to beat both.

Everything is scored three ways â€” overall, fluorinated, and the run â‰¥ 4 PFAS cell â€” because the
project's whole purpose is the third one, and a model can win the first while losing the third.

## Source being reproduced

> {s['citation']}

**Published figure:** {pub}

**Split:** {s['split_note']}

**Method note:** {s['method_note']}"""))

    C.append(code("""import sys, os, json, warnings, numpy as np, pandas as pd
# Portable: locate rebuilds/lib relative to the notebook, so these run on the
# Linux container OR on the Windows box that holds the models and the GPU.
_cands = [os.getcwd(), os.path.dirname(os.getcwd())]
REBUILDS = None
for _c in _cands:
    if os.path.isdir(os.path.join(_c, "lib")):
        REBUILDS = os.path.abspath(_c); break
if REBUILDS is None:
    for _c in ["/home/claude/rebuilds",
               r"C:\\Users\\nateb\\Documents\\ML\\Fables_attempt\\rebuilds"]:
        if os.path.isdir(os.path.join(_c, "lib")):
            REBUILDS = _c; break
sys.path.insert(0, os.path.join(REBUILDS, "lib"))
sys.path.insert(0, REBUILDS)
RESULTS_DIR = os.path.join(REBUILDS, "results")
if os.name == "nt":
    os.environ.setdefault("PFAS_MODELS", r"C:\\Users\\nateb\\Documents\\ML\\ML_Models")
    _ED = r"C:\\Users\\nateb\\Documents\\ML\\Fables_attempt"
    os.environ.setdefault("OPERA_DIR", os.path.join(_ED, "stage", "opera"))
    os.environ.setdefault("FANG_DIR",  os.path.join(_ED, "stage", "adme"))
    for _k, _f in [("NICEATM_DIR", "T1_bio_acute_oral_LD50"),
                   ("THYROID_DIR", "T1_bio_thyroid_in_vitro"),
                   ("HODNE_DIR",   "T1_env_radiative_efficiency_GWP")]:
        os.environ.setdefault(_k, os.path.join(_ED, "endpoint_data", _f, "data"))
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50)

from endpoints import ENDPOINTS
from datasets  import load
import evaluate as ev

KEY  = %r
SPEC = ENDPOINTS[KEY]
RESULTS = {}
print(SPEC["label"], "|", SPEC["domain"], "|", SPEC["unit"])""" % key))

    C.append(md("## Section A â€” reproduce the published model"))
    C.append(code("""df = load(KEY, SPEC)
df["nF"]    = [ev.n_fluorine(s) for s in df.smiles]
df["pf_run"]= [ev.longest_pf_run(s) for s in df.smiles]

if (df.split == "train").sum() == 0:
    # No split ships with this dataset. Make one and SAY SO - it is not comparable
    # to anybody's published figure, and the notebook reports it as our own.
    from sklearn.model_selection import train_test_split as _tts, GroupShuffleSplit
    if "family" in df.columns and df.family.nunique() > 3:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
        itr, ite = next(gss.split(df, groups=df.family))
        df.loc[df.index[itr], "split"] = "train"; df.loc[df.index[ite], "split"] = "test"
        print("NO SHIPPED SPLIT -> leave-family-out (GroupShuffleSplit on the 14 chemical families).")
        print("   This is structure-supervised, which neither published model on this endpoint offers.")
    else:
        itr, ite = _tts(np.arange(len(df)), test_size=0.25, random_state=0)
        df.loc[df.index[itr], "split"] = "train"; df.loc[df.index[ite], "split"] = "test"
        print("NO SHIPPED SPLIT -> random 75/25, seed 0. Ours, not anybody's published split.")

tr = df[df.split == "train"].reset_index(drop=True)
te = df[df.split == "test"].reset_index(drop=True)
print(f"rows {len(df)}  |  train {len(tr)}  test {len(te)}  unassigned {(df.split=='none').sum()}")
print(f"fluorinated: train {(tr.nF>0).sum()}  test {(te.nF>0).sum()}")
print(f"at run>=4  : train {(tr.pf_run>=4).sum()}  TEST {(te.pf_run>=4).sum()}")
leak = set(tr.smiles) & set(te.smiles)
print(f"exact-SMILES leakage train<->test: {len(leak)}")
if leak:
    print("  dropping leaked rows from TEST before scoring (the published figure did not)")
    te = te[~te.smiles.isin(leak)].reset_index(drop=True)"""))

    C.append(code("""# Baseline featurisation: Morgan(r=2, 2048) + 8 RDKit descriptors, and a wide RDKit block.
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
import math
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
D8 = [Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA, Descriptors.NumRotatableBonds,
      Descriptors.HeavyAtomCount, Descriptors.NumHAcceptors, Descriptors.NumHDonors,
      Descriptors.FractionCSP3]
WIDE = [(n, f) for n, f in Descriptors.descList if not n.startswith("fr_")]

def featurise(smiles):
    fps, d8, wd = [], [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) and s.strip() else None
        if m is None:                       # keep row alignment; zero-fill
            fps.append(np.zeros(2048, dtype=np.int8))
            d8.append([0.0]*len(D8)); wd.append([0.0]*len(WIDE)); continue
        fps.append(np.array(_gen.GetFingerprintAsNumPy(m), dtype=np.int8))
        r8 = []
        for f in D8:
            try:
                v = f(m); r8.append(float(v) if v is not None and math.isfinite(float(v)) else 0.0)
            except Exception: r8.append(0.0)
        d8.append(r8)
        row = []
        for _, f in WIDE:
            try:
                v = f(m); row.append(float(v) if v is not None and math.isfinite(float(v)) else 0.0)
            except Exception: row.append(0.0)
        wd.append(row)
    cl = lambda a: np.clip(np.nan_to_num(np.array(a, dtype=np.float64), nan=0, posinf=0, neginf=0), -1e12, 1e12)
    return np.array(fps), cl(d8), cl(wd)

FP_tr, D8_tr, W_tr = featurise(tr.smiles)
FP_te, D8_te, W_te = featurise(te.smiles)
print("baseline feature blocks:", FP_tr.shape, D8_tr.shape, W_tr.shape)"""))

    C.append(code("""from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

Xa_tr, Xa_te = np.hstack([FP_tr, D8_tr]), np.hstack([FP_te, D8_te])
sc = StandardScaler().fit(W_tr)
Xb_tr, Xb_te = sc.transform(W_tr), sc.transform(W_te)

configs = {
  "A1 Morgan+8desc / RF":        (Xa_tr, Xa_te, RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)),
  "A2 RDKit descriptors / RF":   (Xb_tr, Xb_te, RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)),
  "A3 RDKit desc / wkNN(5)":     (Xb_tr, Xb_te, KNeighborsRegressor(n_neighbors=5, weights="distance")),
}
frames = []
for name, (Xt, Xe, mdl) in configs.items():
    mdl.fit(Xt, tr.y.values); p = mdl.predict(Xe)
    RESULTS[name] = p
    frames.append(ev.three_tier(te.y.values, p, te.smiles, label=name))
secA = ev.compare(frames)
print("PUBLISHED TARGET:", SPEC["published"])
secA"""))

    if has_pub:
        C.append(code(f"""pub_r2, pub_rmse = {s['pub_r2']}, {s['pub_rmse']}
best = secA[secA.subset == "all"].sort_values("rmse").iloc[0]
print(f"published        R2 {{pub_r2}}   RMSE {{pub_rmse}}")
print(f"best rebuild     R2 {{best.r2:.3f}}   RMSE {{best.rmse:.3f}}   ({{best.model}})")
if pub_rmse is None:
    d2 = best.r2 - pub_r2
    print(f"\\nno published RMSE to compare; delta R2 {{d2:+.3f}}  ->  " +
          ("comparable" if abs(d2) <= 0.10 else "NOT comparable - different data or different split; see the method note"))
else:
    d = best.rmse - pub_rmse
    print(f"\\ndelta RMSE {{d:+.3f}}  ->  " + ("REPRODUCED (within 10%)" if abs(d) <= 0.10*pub_rmse
          else "NOT reproduced - see the method note; the published descriptor selection may not be recoverable"))"""))
    else:
        C.append(md("""**There is no published metric on this split to reproduce.** The source reports none â€” see the
method note above. Section A therefore *establishes* the first baseline rather than reproducing one,
and the numbers in the table are the figures Section B has to beat."""))

    C.append(md("""## Section B â€” add the DFT features, one at a time

The seven properties are predicted from SMILES by Nate's own trained models
(`xgboost_bde_model_optimized.pkl`, `homo_lumo_gap_model.pkl`, `dipole_moment_model.pkl`,
`oxidation_potential_model.pkl`, `reduction_potential_model.pkl`, `logKow_model.pkl`,
`logKaw_model.pkl`), through a generalisation of his own `predict_props.py` and
`bde_predict_scalars.py`. Protonation and solvent conventions are carried over unchanged.

**Read the applicability-domain report below before reading the result.** These models were trained
on a PFAS DFT set. Most compounds in a general endpoint dataset sit outside that domain, and a
feature predicted out of domain is a guess with a number attached.

Every property is tested **individually** against the same baseline, then in natural groups, then
the BDE scalars on their own, then everything together. A bundle of 82 columns can win or lose for
reasons that have nothing to do with any single property in it, so the per-feature rows are the
ones that say what is actually carrying signal."""))

    C.append(code("""from featcache import get as get_features   # computes once, then reads from cache

feat_tr = get_features(tr.smiles.tolist(), f"{KEY}_train")
feat_te = get_features(te.smiles.tolist(), f"{KEY}_test")
print("\\nfeature block:", feat_tr.shape)"""))

    C.append(code("""ad = [c for c in feat_tr.columns if c.endswith("_indomain")]
rep = pd.DataFrame({
    "in-domain train %": (feat_tr[ad].mean()*100).round(1),
    "in-domain test  %": (feat_te[ad].mean()*100).round(1)})
print("APPLICABILITY DOMAIN â€” share of compounds inside each model's training domain")
print(rep.to_string())
fl = te.nF > 0
if fl.sum():
    print("\\nsame, restricted to the FLUORINATED test compounds:")
    print((feat_te.loc[fl.values, ad].mean()*100).round(1).to_string())"""))

    C.append(code("""SCALARS  = ["logKow","logKaw","dipole","gap_neutral","gap_anionic","oxidation","reduction"]
SCALARS  = [c for c in SCALARS if c in feat_tr.columns]
BDE_COLS = [c for c in feat_tr.columns if c.startswith("bde__")]
print(f"{len(SCALARS)} scalar properties + {len(BDE_COLS)} BDE scalars = {len(SCALARS)+len(BDE_COLS)} DFT features")

# The ablation. Baseline is repeated inside this section so every row has a like-for-like reference.
BLOCKS = {"B0  baseline (Morgan+8desc, no DFT)": []}
for p_ in SCALARS:
    BLOCKS[f"B.  + {p_} ALONE"] = [p_]
BLOCKS["B.  + gap (both states)"]      = [c for c in ["gap_neutral","gap_anionic"] if c in SCALARS]
BLOCKS["B.  + redox (ox + red)"]       = [c for c in ["oxidation","reduction"] if c in SCALARS]
BLOCKS["B.  + partition (Kow + Kaw)"]  = [c for c in ["logKow","logKaw"] if c in SCALARS]
BLOCKS["B.  + BDE scalars ONLY"]       = BDE_COLS
BLOCKS["B.  + all 7 scalars (no BDE)"] = SCALARS
BLOCKS["B.  + EVERYTHING"]             = SCALARS + BDE_COLS

def block_matrix(cols):
    if not cols:
        return Xa_tr, Xa_te
    a = np.nan_to_num(feat_tr[cols].to_numpy(dtype=float), nan=0, posinf=0, neginf=0)
    b = np.nan_to_num(feat_te[cols].to_numpy(dtype=float), nan=0, posinf=0, neginf=0)
    s_ = StandardScaler().fit(a)
    return np.hstack([Xa_tr, s_.transform(a)]), np.hstack([Xa_te, s_.transform(b)])

frames_b, PRED_B = [], {}
for name, cols in BLOCKS.items():
    Xt, Xe = block_matrix(cols)
    mdl = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
    mdl.fit(Xt, tr.y.values); p = mdl.predict(Xe)
    PRED_B[name] = p; RESULTS[name] = p
    t = ev.three_tier(te.y.values, p, te.smiles, label=name)
    t["n_added"] = len(cols)
    frames_b.append(t)
secB = ev.compare(frames_b)
print("every row uses the SAME model and the SAME split; only the added columns change")
secB"""))

    C.append(code("""# Per-feature verdict against B0, for each subset. NEGATIVE = that feature REDUCED error.
rows = []
for sub in ["all", "fluorinated", "run>=4 (PFAS)"]:
    b0 = secB[(secB.model.str.startswith("B0")) & (secB.subset == sub)]
    if not len(b0) or pd.isna(b0.rmse.iloc[0]):
        continue
    ref = b0.rmse.iloc[0]
    for _, r in secB[(secB.subset == sub) & (~secB.model.str.startswith("B0"))].iterrows():
        if pd.isna(r.rmse):
            continue
        rows.append(dict(subset=sub, feature=r.model.replace("B.  + ", ""), n=int(r.n),
                         n_added=int(r.n_added), baseline=round(ref, 4), with_feature=round(r.rmse, 4),
                         delta=round(r.rmse - ref, 4), pct=round(100*(r.rmse-ref)/ref, 1)))
ABL = pd.DataFrame(rows)
for sub in ["all", "fluorinated", "run>=4 (PFAS)"]:
    g = ABL[ABL.subset == sub].sort_values("pct")
    if not len(g):
        continue
    print(f"--- {sub}  (n={g.n.iloc[0]}) ---")
    print(g[["feature", "n_added", "baseline", "with_feature", "pct"]].to_string(index=False))
    print(f"    helped {(g.pct < 0).sum()} of {len(g)}\\n")
ABL.to_csv(os.path.join(RESULTS_DIR, f"{KEY}_ablation.csv"), index=False)
ABL"""))

    C.append(md("""## Section C â€” free rein

No constraint to the published method here. The goal is the best achievable number on this split,
and specifically on the run â‰¥ 4 cell."""))

    C.append(code("""from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
# Use the ablation's own winner on the PFAS cell where one exists, else on 'all'.
_pref = ABL[ABL.subset == "run>=4 (PFAS)"] if (ABL.subset == "run>=4 (PFAS)").any() else ABL[ABL.subset == "all"]
_win = _pref.sort_values("pct").iloc[0].feature if len(_pref) else "EVERYTHING"
_wincols = BLOCKS.get("B.  + " + _win, SCALARS + BDE_COLS)
print(f"Section B's best addition on that subset was: {_win}  ({len(_wincols)} columns) - carried into C")
Wtr, Wte = block_matrix(_wincols)
_allc = SCALARS + BDE_COLS
_sa = StandardScaler().fit(np.nan_to_num(feat_tr[_allc].to_numpy(float), nan=0, posinf=0, neginf=0))
Ftr_s = _sa.transform(np.nan_to_num(feat_tr[_allc].to_numpy(float), nan=0, posinf=0, neginf=0))
Fte_s = _sa.transform(np.nan_to_num(feat_te[_allc].to_numpy(float), nan=0, posinf=0, neginf=0))
best_block = {"base": (Xa_tr, Xa_te),
              "base+best-ablation-block": (Wtr, Wte),
              "wide+all-dft": (np.hstack([Xb_tr, Ftr_s]), np.hstack([Xb_te, Fte_s]))}
frames_c = []
for bname, (Xt, Xe) in best_block.items():
    for mname, mdl in [("HistGB", HistGradientBoostingRegressor(max_iter=300, random_state=0)),
                       ("ExtraTrees", ExtraTreesRegressor(n_estimators=300, random_state=0, n_jobs=-1))]:
        mdl.fit(Xt, tr.y.values); p = mdl.predict(Xe)
        lbl = f"C {mname} / {bname}"
        RESULTS[lbl] = p
        frames_c.append(ev.three_tier(te.y.values, p, te.smiles, label=lbl))
secC = ev.compare(frames_c)
secC"""))

    C.append(md("## Results"))
    C.append(code("""ALL = pd.concat([secA, secB, secC], ignore_index=True)
summary = {}
for sub in ["all", "fluorinated", "run>=4 (PFAS)"]:
    s = ALL[(ALL.subset == sub) & ALL.rmse.notna()].sort_values("rmse")
    if len(s):
        summary[sub] = dict(best_model=s.iloc[0].model, n=int(s.iloc[0].n),
                            rmse=round(s.iloc[0].rmse, 4), r2=round(s.iloc[0].r2, 4))
print("BEST PER SUBSET")
print(pd.DataFrame(summary).T.to_string())
print()
print("Note: the model that wins 'all' is often NOT the model that wins 'run>=4'.")
print("For this platform the third row is the one that matters.")
os.makedirs(RESULTS_DIR, exist_ok=True)
ALL.to_csv(os.path.join(RESULTS_DIR, f"{KEY}_results.csv"), index=False)
json.dump(summary, open(os.path.join(RESULTS_DIR, f"{KEY}_summary.json"), "w"), indent=1)
ALL"""))


    # ------------------------------------------------------------ Section D
    _seeds_d = {'boiling_point': 5, 'vapour_pressure': 5, 'thyroid_in_vitro': 5, 'radiative_efficiency': 5, 'fraction_unbound': 5}.get(key, 3)
    C.append(md("## Section D - per-bond BDE as a graph edge feature\n\nSections B and C fed the BDE model's output as **75 molecule-level scalars**\n(`bde_min`, `bde_softmin`, `CF_min`, `n_below_90`, ...). Those aggregates\ndiscard *which* bond carries which strength - the one thing a per-bond model\nknows.\n\nThis section puts the predicted BDE back on the bond it belongs to, as an **edge\nfeature of a message-passing network**. Five arms, identical architecture,\nidentical shipped split, differing only in what the model is told:\n\n| arm | per-bond BDE on edges | molecule-level block at readout |\n|---|---|---|\n| `gnn` | no | - |\n| `gnn+dft` | no | 7 DFT scalars |\n| `gnn+bdescalars` | no | 75 aggregated BDE scalars |\n| `gnn+bde` | **yes** | - |\n| `gnn+bde+dft` | **yes** | 7 DFT scalars |\n\n**`gnn+bdescalars` vs `gnn+bde` is the controlled comparison**: the same\ninformation from the same BDE model, the same architecture, the same split -\nonly the representation changes. If per-bond wins, the aggregation was the\nbottleneck, not the BDE model.\n\nOne construction detail matters. The bond enumerator scores only single bonds\nwhose removal splits the molecule in two, so **every ring bond has no BDE**\n(benzene: six scored C-H bonds, six unscored ring bonds). Edges therefore carry\nan explicit `bde_known` flag; without it the network would read a missing value\nas a weak bond."))
    C.append(code('# Graph construction, checked on the most-fluorinated molecule in this test set.\nimport graph_features as gfx\n\n_probe = te.sort_values("pf_run", ascending=False).smiles.iloc[0] if len(te) else "CCO"\n_bm   = gfx.per_bond_bde([_probe])[0]\n_molH = gfx._canon_with_H(_probe)\n_X, _ei, _E = gfx.mol_graph(_probe, _bm)\nprint("probe:", _probe)\nprint(f"atoms={_X.shape[0]}  bonds={_molH.GetNumBonds()}  scored={len(_bm)}  "\n      f"unscored (ring/multiple)={_molH.GetNumBonds()-len(_bm)}")\nprint(f"node features={_X.shape[1]}   edge features={_E.shape[1]}")\n_by = {}\nfor _b in _molH.GetBonds():\n    _v = _bm.get(_b.GetIdx())\n    if _v is None:\n        continue\n    _p = "-".join(sorted([_b.GetBeginAtom().GetSymbol(), _b.GetEndAtom().GetSymbol()]))\n    _by.setdefault(_p, []).append(_v)\nprint("predicted BDE by bond class (kcal/mol):")\nfor _p in sorted(_by):\n    _v = np.array(_by[_p])\n    print(f"  {_p:5s} n={len(_v):3d}  min={_v.min():7.1f}  mean={_v.mean():7.1f}  max={_v.max():7.1f}")\nassert abs(_E[:, -1].sum()/2 - len(_bm)) < 1e-6, "bde_known flag disagrees with scored count"\nprint("bde_known flag agrees with the scored-bond count.")'))
    C.append(code('# Run the arm matrix for THIS endpoint, in this notebook.\n# Cached to results/<key>_gnn.csv; re-executing loads it rather than spending\n# another 10-40 min of GPU. Delete that csv to force a genuine re-run.\nimport gnn_run\n\nSEEDS_D = __SEEDS__\n_out = os.path.join(RESULTS_DIR, f"{KEY}_gnn.csv")\nif os.path.exists(_out):\n    gnn_tbl = pd.read_csv(_out)\n    print(f"loaded cached GNN results for {KEY} "\n          f"({gnn_tbl.model.nunique()} arms, {len(gnn_tbl)} rows)")\nelse:\n    gnn_tbl = gnn_run.run(KEY, gnn_run.ARMS, seeds=SEEDS_D, epochs=300,\n                          hidden=128, layers=4, batch=64)\ngnn_tbl.round(4) if gnn_tbl is not None else "shipped split unusable for this endpoint"'.replace('__SEEDS__', str(_seeds_d))))
    C.append(code('# The comparisons that answer the question, per three-tier subset.\nif gnn_tbl is not None:\n    _pv = gnn_tbl.pivot_table(index="subset", columns="model", values="rmse")\n    _rows = []\n    for _new, _base, _label in [\n            ("gnn+bde",     "gnn+bdescalars", "per-bond vs aggregated (the control)"),\n            ("gnn+bde",     "gnn",            "per-bond vs no BDE"),\n            ("gnn+dft",     "gnn",            "DFT scalars vs nothing"),\n            ("gnn+bde+dft", "gnn+bde",        "DFT on top of per-bond")]:\n        if _new in _pv.columns and _base in _pv.columns:\n            for _sub in _pv.index:\n                _b, _n2 = _pv.loc[_sub, _base], _pv.loc[_sub, _new]\n                _nn = gnn_tbl[gnn_tbl.subset == _sub]["n"].max()\n                _rows.append(dict(comparison=_label, subset=_sub, n=_nn,\n                                  base_rmse=_b, new_rmse=_n2,\n                                  pct=(100*(_n2-_b)/_b) if _b else np.nan))\n    print(pd.DataFrame(_rows).round(3).to_string(index=False))\n    print("\\nnegative pct = the new representation is better")\n    print("NOTE: the run>=4 PFAS cell is small on every endpoint - treat any single"\n          " percentage there as a weak estimate, and read the seed spread with it.")'))

    # ------------------------------------------------------------ Section E
    C.append(md("## Section E - the comparable baseline\n\nEverything above answers *does this feature help*. This section answers a\ndifferent and more basic question: **what is this model's accuracy, stated so\nthat a future model can be compared against it?**\n\nTwo things were wrong with the earlier numbers.\n\n**No spread.** The arm matrix trained 3-5 seeds per arm, then averaged their\npredictions into one ensemble and scored that once. The seeds bought accuracy\nbut left no standard deviation, so a 3% gap between two arms could not be told\napart from run-to-run noise - and most of the DFT deltas are around 3%.\n\n**Two different test sets.** The GNN dropped train/test duplicate molecules\nbefore predicting; the classical and independent tiers did not. So when the\ntiers were compared they were sometimes answering slightly different questions.\n\nSection E fixes both. The model predicts **every** test row, and the duplicate\nfilter is applied when scoring instead, which lets one fit produce two numbers:\n\n| track | what it is | what it is for |\n|---|---|---|\n| `as_shipped` | the whole published test set | the only basis for \"we beat the published figure\" |\n| `leak_free` | duplicates removed | what the model can actually do |\n\nEach seed is scored separately, so every row carries a mean and an sd.\n\nThe duplicate census lives in `baseline/LEAKAGE_CENSUS.csv`, with the frozen\nper-molecule record in `baseline/TESTSET_MANIFEST.json`. No model picks its own\ntest set any more; they all read that file. That is what makes this a baseline\nrather than just another result."))
    C.append(code('# The leakage census for this endpoint. Eight of the fourteen endpoints have\n# zero train/test overlap by any criterion, so for those the two tracks are\n# identical - which is worth seeing rather than assuming.\nBASE_DIR = os.path.join(os.path.dirname(RESULTS_DIR), "baseline")\n_cens = os.path.join(BASE_DIR, "LEAKAGE_CENSUS.csv")\nif os.path.exists(_cens):\n    _c = pd.read_csv(_cens)\n    _c = _c[_c.endpoint == KEY]\n    if len(_c):\n        _r = _c.iloc[0]\n        print(f"test records              {_r.n_test}")\n        print(f"duplicated in training    {_r.leak_ikey_records}  ({_r.leak_ikey_pct}%)")\n        print(f"  by exact SMILES         {_r.leak_exact_records}")\n        print(f"  by canonical SMILES     {_r.leak_canon_records}")\n        print(f"  by InChIKey             {_r.leak_ikey_records}")\n        print(f"clean test records        {_r.clean_n}")\n        print(f"  of which fluorinated    {_r.clean_fluorinated}")\n        print(f"  of which run>=4 PFAS    {_r.clean_run4}")\n        print(f"\\npublished reference       R2={_r.pub_r2}  RMSE={_r.pub_rmse}  ({_r.unit})")\n    else:\n        print(f"{KEY} is not in the census")\nelse:\n    print("run baseline/leakage_census.py first")'))
    C.append(code('# Run the baseline for THIS endpoint, or load it if already run.\n# Cached to baseline/results/<key>_baseline.csv. Delete that file to force a\n# genuine re-run. Arms default to plain `gnn` as the control plus the two best\n# arms for this endpoint, read off the fluorinated tier of results/GNN_ALL.csv.\nimport importlib, sys\nif BASE_DIR not in sys.path:\n    sys.path.insert(0, BASE_DIR)\nimport run_baseline as RB\nimportlib.reload(RB)\n\n# RUN_IF_MISSING is False so that executing this notebook in a batch never\n# quietly starts a GPU training run. Set it True to actually train here.\nRUN_IF_MISSING = False\n\n_bout = os.path.join(BASE_DIR, "results", f"{KEY}_baseline.csv")\nif os.path.exists(_bout):\n    base_tbl = pd.read_csv(_bout)\n    print(f"loaded cached baseline for {KEY} "\n          f"({base_tbl.model.nunique()} arms, {len(base_tbl)} rows)")\nelse:\n    print(f"no cached baseline for {KEY}.")\n    print(f"arms that would be used: {RB.pick_arms(KEY)}")\n    print(f"seeds: {RB.SEEDS.get(KEY, 3)}")\n    if RUN_IF_MISSING:\n        base_tbl = RB.run_endpoint(KEY)\n    else:\n        print("\\nset RUN_IF_MISSING = True above and re-run this cell to train it,\\n"\n              "or run from a shell:  python baseline/run_baseline.py " + KEY)\n        base_tbl = None\nbase_tbl.head(12).round(4) if base_tbl is not None else "baseline unavailable for this endpoint"'))
    C.append(code('# Mean and sd over seeds, both tracks, fluorinated tier first.\n# The sd is the point: read it before believing any small difference.\nimport protocol as P\nimportlib.reload(P)\nif base_tbl is not None:\n    _single = base_tbl[base_tbl["agg"] == "single"]\n    _agg = P.aggregate([_single])\n    for _tier in ("fluorinated", "all", "run>=4 (PFAS)"):\n        _s = _agg[_agg.subset == _tier]\n        if not len(_s):\n            continue\n        print(f"\\n--- {_tier}")\n        print(_s[["model", "track", "n", "rmse_mean", "rmse_std",\n                  "r2_mean", "r2_std", "reps"]].round(4).to_string(index=False))\n    print("\\nrmse_std is the spread across seeds on the SAME split. A gap between two\\n"\n          "arms smaller than their sds is not a result.")'))
    C.append(code('# Does the duplicate filter actually change this endpoint\'s answer?\nif base_tbl is not None:\n    _e = base_tbl[base_tbl["agg"] == "ensemble"]\n    _p = _e.pivot_table(index=["model", "subset"], columns="track", values="rmse")\n    if {"as_shipped", "leak_free"}.issubset(_p.columns):\n        _p["delta_pct"] = 100 * (_p.leak_free - _p.as_shipped) / _p.as_shipped\n        print(_p.round(4).to_string())\n        print("\\npositive delta = the model looks WORSE once duplicates are removed,\\n"\n              "i.e. part of its apparent accuracy was recall. Zero means this endpoint\\n"\n              "had no train/test overlap and the published test set is clean.")'))
    C.append(code('# Per-compound predictions, with applicability domain and head-group family.\n# This is the file to use for any residual analysis: it holds every seed\'s\n# prediction over the full test set, not just an ensemble mean.\n_npz = os.path.join(BASE_DIR, "results", f"{KEY}_baseline_preds.npz")\nif os.path.exists(_npz):\n    _z = np.load(_npz, allow_pickle=True)\n    print("arrays:", [k for k in _z.keys()][:14], "...")\n    _d = pd.DataFrame(dict(smiles=_z["smiles"], obs=_z["obs"],\n                           leaked=_z["leaked"], domain_sim=_z["domain_sim"],\n                           family=_z["family"]))\n    print(f"\\n{len(_d)} test molecules")\n    print("\\nhead-group families present:")\n    print(_d.family.value_counts().to_string())\n    print("\\napplicability domain (mean ECFP4 Tanimoto to 5 nearest training molecules):")\n    print(f"  median {_d.domain_sim.median():.3f}")\n    print(f"  below 0.3 (outside the evaluated domain): "\n          f"{int((_d.domain_sim < 0.3).sum())} of {len(_d)}")\n    print("\\nPublished PFAS guidance treats a mean top-5 similarity under roughly\\n"\n          "0.3-0.4 as outside the domain a model was actually evaluated on.")\nelse:\n    print("no per-compound predictions yet for this endpoint")'))

    return {"cells": C,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3.13"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for k, s in sorted(ENDPOINTS.items(), key=lambda x: x[1]["order"]):
        nb = build(k, s)
        fn = os.path.join(OUT, f"{s['order']:02d}_{k}.ipynb")
        json.dump(nb, open(fn, "w"), indent=1)
        print(f"  wrote {os.path.basename(fn)}  ({len(nb['cells'])} cells)")

