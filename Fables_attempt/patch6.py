p = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\make_notebook.py"
s = open(p, encoding="utf-8").read()

SEEDS = {"boiling_point": 5, "vapour_pressure": 5, "thyroid_in_vitro": 5,
         "radiative_efficiency": 5, "fraction_unbound": 5}

marker = '    C.append(md("""## Section C'
assert s.count(marker) == 1, s.count(marker)

section_d = '''
    # ---------------------------------------------------------------- Section D
    _seeds = {"boiling_point": 5, "vapour_pressure": 5, "thyroid_in_vitro": 5,
              "radiative_efficiency": 5, "fraction_unbound": 5}.get(key, 3)

    C.append(md("""## Section D \\u2014 per-bond BDE as a graph edge feature

Sections B and C fed the BDE model's output as **75 molecule-level scalars**
(`bde_min`, `bde_softmin`, `CF_min`, `n_below_90`, ...). Those aggregates
discard *which* bond carries which strength, which is the one thing a per-bond
model knows.

This section puts the predicted BDE back on the bond it belongs to, as an **edge
feature of a message-passing network**, and tests five arms with identical
architecture and the identical shipped split:

| arm | per-bond BDE on edges | molecule-level block at readout |
|---|---|---|
| `gnn` | no | \\u2014 |
| `gnn+dft` | no | 7 DFT scalars |
| `gnn+bdescalars` | no | 75 aggregated BDE scalars |
| `gnn+bde` | **yes** | \\u2014 |
| `gnn+bde+dft` | **yes** | 7 DFT scalars |

**`gnn+bdescalars` vs `gnn+bde` is the controlled comparison** \\u2014 same
information from the same BDE model, same architecture, same split, only the
representation differs. If per-bond wins, the aggregation was the bottleneck and
not the BDE model.

Note that the enumerator scores only single bonds whose removal splits the
molecule, so **every ring bond has no BDE**. Edges therefore carry an explicit
`bde_known` flag; without it the network would read a missing value as a weak
bond."""))

    C.append(code("""# graph construction, on a molecule we can check by eye
import graph_features as gfx

_probe = SMI_TEST[0] if len(SMI_TEST) else "CCO"
_bm = gfx.per_bond_bde([_probe])[0]
_molH = gfx._canon_with_H(_probe)
_X, _ei, _E = gfx.mol_graph(_probe, _bm)
print("probe:", _probe)
print(f"atoms={_X.shape[0]}  bonds={_molH.GetNumBonds()}  "
      f"scored={len(_bm)}  unscored={_molH.GetNumBonds()-len(_bm)}")
print(f"node features {_X.shape[1]}   edge features {_E.shape[1]}")
_by = {}
for _b in _molH.GetBonds():
    _v = _bm.get(_b.GetIdx())
    if _v is None: continue
    _p = "-".join(sorted([_b.GetBeginAtom().GetSymbol(), _b.GetEndAtom().GetSymbol()]))
    _by.setdefault(_p, []).append(_v)
for _p in sorted(_by):
    import numpy as _np
    _v = _np.array(_by[_p])
    print(f"  {_p:5s} n={len(_v):3d}  min={_v.min():7.1f}  max={_v.max():7.1f}")"""))

    C.append(code("""# run the arm matrix for THIS endpoint, in this notebook.
# Results are cached to results/<key>_gnn.csv; re-executing the notebook loads
# them rather than spending another 10-40 minutes of GPU.
import os, pandas as pd, gnn_run

_out = os.path.join(RESULTS, f"{KEY}_gnn.csv")
if os.path.exists(_out):
    gnn_tbl = pd.read_csv(_out)
    print(f"loaded cached GNN results for {KEY} "
          f"({gnn_tbl.model.nunique()} arms)  -- delete the csv to force a re-run")
else:
    gnn_tbl = gnn_run.run(KEY, gnn_run.ARMS, seeds=SEEDS_D, epochs=300,
                          hidden=128, layers=4, batch=64)
gnn_tbl.round(4) if gnn_tbl is not None else "shipped split unusable for this endpoint\""""))

    C.append(code("""# the two comparisons that answer the question, per three-tier subset
if gnn_tbl is not None:
    _p = gnn_tbl.pivot_table(index="subset", columns="model", values="rmse")
    _rows = []
    for _new, _base, _label in [
            ("gnn+bde", "gnn+bdescalars", "per-bond vs aggregated"),
            ("gnn+bde", "gnn", "per-bond vs no BDE"),
            ("gnn+dft", "gnn", "DFT scalars vs nothing"),
            ("gnn+bde+dft", "gnn+bde", "adding DFT on top of per-bond")]:
        if _new in _p.columns and _base in _p.columns:
            for _sub in _p.index:
                _b, _n2 = _p.loc[_sub, _base], _p.loc[_sub, _new]
                _nn = gnn_tbl[gnn_tbl.subset == _sub]["n"].max()
                _rows.append(dict(comparison=_label, subset=_sub, n=_nn,
                                  base_rmse=_b, new_rmse=_n2,
                                  pct=100*(_n2-_b)/_b if _b else float("nan")))
    _d = pd.DataFrame(_rows)
    print(_d.round(3).to_string(index=False))
    print("\\nnegative pct = the new representation is better")"""))

'''

# SEEDS_D constant needs to exist in the notebook preamble; add it next to KEY
s = s.replace(marker, section_d + marker, 1)

# move Section D AFTER Section C: simplest is to append at the very end instead.
# Undo the insertion and append after the Section C block by locating the return.
s = s.replace(section_d + marker, marker, 1)

# find the return statement of build() and insert Section D just before it
import re
m = list(re.finditer(r"\n    return (\w+)\n", s))
assert m, "could not find build() return"
last = m[-1]
s = s[:last.start()] + "\n" + section_d + s[last.start():]
open(p, "w", encoding="utf-8").write(s)
print("make_notebook.py: Section D appended before build() return")
print("return var was:", last.group(1))
