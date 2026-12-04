"""Patch make_notebook.py: portable paths + Section D (per-bond BDE GNN)."""
import re

P = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\make_notebook.py"
s = open(P, encoding="utf-8").read()

# ---------------------------------------------------------------- 1. portability
OLD_PRE = 'sys.path.insert(0, "/home/claude/rebuilds/lib")'
NEW_PRE = '''# Portable: locate rebuilds/lib relative to the notebook, so these run on the
# Linux container OR on the Windows box that holds the models and the GPU.
_cands = [os.getcwd(), os.path.dirname(os.getcwd())]
REBUILDS = None
for _c in _cands:
    if os.path.isdir(os.path.join(_c, "lib")):
        REBUILDS = os.path.abspath(_c); break
if REBUILDS is None:
    for _c in ["/home/claude/rebuilds",
               r"C:\\\\Users\\\\nateb\\\\Documents\\\\ML\\\\Fables_attempt\\\\rebuilds"]:
        if os.path.isdir(os.path.join(_c, "lib")):
            REBUILDS = _c; break
sys.path.insert(0, os.path.join(REBUILDS, "lib"))
sys.path.insert(0, REBUILDS)
RESULTS_DIR = os.path.join(REBUILDS, "results")
if os.name == "nt":
    os.environ.setdefault("PFAS_MODELS", r"C:\\\\Users\\\\nateb\\\\Documents\\\\ML\\\\ML_Models")
    _ED = r"C:\\\\Users\\\\nateb\\\\Documents\\\\ML\\\\Fables_attempt"
    os.environ.setdefault("OPERA_DIR", os.path.join(_ED, "stage", "opera"))
    os.environ.setdefault("FANG_DIR",  os.path.join(_ED, "stage", "adme"))
    for _k, _f in [("NICEATM_DIR", "T1_bio_acute_oral_LD50"),
                   ("THYROID_DIR", "T1_bio_thyroid_in_vitro"),
                   ("HODNE_DIR",   "T1_env_radiative_efficiency_GWP")]:
        os.environ.setdefault(_k, os.path.join(_ED, "endpoint_data", _f, "data"))'''
assert s.count(OLD_PRE) == 1, f"preamble marker count={s.count(OLD_PRE)}"
s = s.replace(OLD_PRE, NEW_PRE)

# ---------------------------------------------------------------- 2. Section D
MD_D = r'''## Section D \u2014 per-bond BDE as a graph edge feature

Sections B and C fed the BDE model's output as **75 molecule-level scalars**
(`bde_min`, `bde_softmin`, `CF_min`, `n_below_90`, ...). Those aggregates
discard *which* bond carries which strength \u2014 the one thing a per-bond model
knows.

This section puts the predicted BDE back on the bond it belongs to, as an **edge
feature of a message-passing network**. Five arms, identical architecture,
identical shipped split, differing only in what the model is told:

| arm | per-bond BDE on edges | molecule-level block at readout |
|---|---|---|
| `gnn` | no | \u2014 |
| `gnn+dft` | no | 7 DFT scalars |
| `gnn+bdescalars` | no | 75 aggregated BDE scalars |
| `gnn+bde` | **yes** | \u2014 |
| `gnn+bde+dft` | **yes** | 7 DFT scalars |

**`gnn+bdescalars` vs `gnn+bde` is the controlled comparison**: the same
information from the same BDE model, the same architecture, the same split \u2014
only the representation changes. If per-bond wins, the aggregation was the
bottleneck, not the BDE model.

One construction detail matters. The bond enumerator scores only single bonds
whose removal splits the molecule in two, so **every ring bond has no BDE**
(benzene: six scored C-H bonds, six unscored ring bonds). Edges therefore carry
an explicit `bde_known` flag; without it the network would read a missing value
as a weak bond.'''

CODE_D1 = r'''# Graph construction, checked on the most-fluorinated molecule in this test set.
import graph_features as gfx

_probe = te.sort_values("pf_run", ascending=False).smiles.iloc[0] if len(te) else "CCO"
_bm   = gfx.per_bond_bde([_probe])[0]
_molH = gfx._canon_with_H(_probe)
_X, _ei, _E = gfx.mol_graph(_probe, _bm)
print("probe:", _probe)
print(f"atoms={_X.shape[0]}  bonds={_molH.GetNumBonds()}  scored={len(_bm)}  "
      f"unscored (ring/multiple)={_molH.GetNumBonds()-len(_bm)}")
print(f"node features={_X.shape[1]}   edge features={_E.shape[1]}")
_by = {}
for _b in _molH.GetBonds():
    _v = _bm.get(_b.GetIdx())
    if _v is None:
        continue
    _p = "-".join(sorted([_b.GetBeginAtom().GetSymbol(), _b.GetEndAtom().GetSymbol()]))
    _by.setdefault(_p, []).append(_v)
print("predicted BDE by bond class (kcal/mol):")
for _p in sorted(_by):
    _v = np.array(_by[_p])
    print(f"  {_p:5s} n={len(_v):3d}  min={_v.min():7.1f}  mean={_v.mean():7.1f}  max={_v.max():7.1f}")
assert abs(_E[:, -1].sum()/2 - len(_bm)) < 1e-6, "bde_known flag disagrees with scored count"
print("bde_known flag agrees with the scored-bond count.")'''

CODE_D2 = r'''# Run the arm matrix for THIS endpoint, in this notebook.
# Cached to results/<key>_gnn.csv; re-executing loads it rather than spending
# another 10-40 min of GPU. Delete that csv to force a genuine re-run.
import gnn_run

SEEDS_D = __SEEDS__
_out = os.path.join(RESULTS_DIR, f"{KEY}_gnn.csv")
if os.path.exists(_out):
    gnn_tbl = pd.read_csv(_out)
    print(f"loaded cached GNN results for {KEY} "
          f"({gnn_tbl.model.nunique()} arms, {len(gnn_tbl)} rows)")
else:
    gnn_tbl = gnn_run.run(KEY, gnn_run.ARMS, seeds=SEEDS_D, epochs=300,
                          hidden=128, layers=4, batch=64)
gnn_tbl.round(4) if gnn_tbl is not None else "shipped split unusable for this endpoint"'''

CODE_D3 = r'''# The comparisons that answer the question, per three-tier subset.
if gnn_tbl is not None:
    _pv = gnn_tbl.pivot_table(index="subset", columns="model", values="rmse")
    _rows = []
    for _new, _base, _label in [
            ("gnn+bde",     "gnn+bdescalars", "per-bond vs aggregated (the control)"),
            ("gnn+bde",     "gnn",            "per-bond vs no BDE"),
            ("gnn+dft",     "gnn",            "DFT scalars vs nothing"),
            ("gnn+bde+dft", "gnn+bde",        "DFT on top of per-bond")]:
        if _new in _pv.columns and _base in _pv.columns:
            for _sub in _pv.index:
                _b, _n2 = _pv.loc[_sub, _base], _pv.loc[_sub, _new]
                _nn = gnn_tbl[gnn_tbl.subset == _sub]["n"].max()
                _rows.append(dict(comparison=_label, subset=_sub, n=_nn,
                                  base_rmse=_b, new_rmse=_n2,
                                  pct=(100*(_n2-_b)/_b) if _b else np.nan))
    print(pd.DataFrame(_rows).round(3).to_string(index=False))
    print("\nnegative pct = the new representation is better")
    print("NOTE: the run>=4 PFAS cell is small on every endpoint - treat any single"
          " percentage there as a weak estimate, and read the seed spread with it.")'''

SEEDS = {"boiling_point": 5, "vapour_pressure": 5, "thyroid_in_vitro": 5,
         "radiative_efficiency": 5, "fraction_unbound": 5}

block = (
    "\n    # ------------------------------------------------------------ Section D\n"
    "    _seeds_d = %r.get(key, 3)\n" % SEEDS
    + "    C.append(md(%r))\n" % MD_D
    + "    C.append(code(%r))\n" % CODE_D1
    + "    C.append(code(%r.replace('__SEEDS__', str(_seeds_d))))\n" % CODE_D2
    + "    C.append(code(%r))\n" % CODE_D3
)

# build() ends with a dict literal, not a named variable
ANCHOR = '    return {"cells": C,'
assert s.count(ANCHOR) == 1, f"anchor count={s.count(ANCHOR)}"
s = s.replace(ANCHOR, block + "\n" + ANCHOR, 1)

# the summary json is written to a hardcoded Linux path too
OLDJ = 'json.dump(summary, open(f"/home/claude/rebuilds/results/{KEY}_summary.json", "w"), indent=1)'
NEWJ = 'json.dump(summary, open(os.path.join(RESULTS_DIR, f"{KEY}_summary.json"), "w"), indent=1)'
if OLDJ in s:
    s = s.replace(OLDJ, NEWJ)
    print("also fixed the hardcoded summary-json path")

open(P, "w", encoding="utf-8").write(s)
print("patched. build() returns:", last.group(1))
