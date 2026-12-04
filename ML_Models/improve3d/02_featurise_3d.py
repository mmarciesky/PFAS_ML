"""02_featurise_3d.py -- ONE cheap conformer per unique SMILES, then RDKit's 3D block.

Deliberately the cheap option: AddHs -> EmbedMolecule(ETKDGv3, fixed seed) ->
MMFFOptimizeMolecule, falling back to UFF when MMFF typing fails. ONE conformer.
No ensembles, no ensemble averaging, no xTB.

Descriptors: the 11 shape/inertia terms (Asphericity, Eccentricity,
InertialShapeFactor, NPR1, NPR2, PMI1/2/3, RadiusOfGyration, SpherocityIndex, PBF)
= block "core", plus AUTOCORR3D + RDF + MORSE + WHIM + GETAWAY = block "long"
(the probe in 00 measured all five at < 0.2 ms/mol each, so they are kept).

Cached to _cache/desc3d.parquet keyed by canonical SMILES; conformers to
_cache/conformers.sdf. A re-run reuses the cache and recomputes nothing.
Embed outcome is recorded for EVERY molecule -- nothing is silently dropped.

Writes _cache/desc3d.parquet, _cache/embed_status.csv, _cache/conformers.sdf,
       _out/02_featurise.txt
"""
import os, sys, time, json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors3D, rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "_cache")
OUT = os.path.join(HERE, "_out")
log = open(os.path.join(OUT, "02_featurise.txt"), "w", encoding="utf-8")


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.write(s + "\n")
    log.flush()


SEED = 0xC0FFEE
PARQ = os.path.join(CACHE, "desc3d.parquet")
STAT = os.path.join(CACHE, "embed_status.csv")
SDF = os.path.join(CACHE, "conformers.sdf")

CORE = ["Asphericity", "Eccentricity", "InertialShapeFactor", "NPR1", "NPR2",
        "PMI1", "PMI2", "PMI3", "RadiusOfGyration", "SpherocityIndex", "PBF"]
LONG = {"AUTOCORR3D": (rdMolDescriptors.CalcAUTOCORR3D, 80),
        "RDF": (rdMolDescriptors.CalcRDF, 210),
        "MORSE": (rdMolDescriptors.CalcMORSE, 224),
        "WHIM": (rdMolDescriptors.CalcWHIM, 114),
        "GETAWAY": (rdMolDescriptors.CalcGETAWAY, 273)}

todo = pd.read_csv(os.path.join(CACHE, "smiles_todo.csv"))["canonical_smiles"].tolist()
p(f"unique SMILES to featurise: {len(todo)}")

have = set()
old = None
if os.path.exists(PARQ):
    old = pd.read_parquet(PARQ)
    have = set(old.index)
    p(f"cache hit: {len(have)} SMILES already done")
need = [s for s in todo if s not in have]
p(f"to compute now: {len(need)}")

rows, status = [], []
writer = Chem.SDWriter(SDF) if need else None
t_all0 = time.perf_counter()
t_embed = t_opt = t_core = 0.0
t_long = {k: 0.0 for k in LONG}

for i, s in enumerate(need):
    rec = {"canonical_smiles": s}
    mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if mol is None:
        status.append({**rec, "formal_charge": np.nan, "outcome": "parse_failed",
                       "forcefield": ""})
        continue
    q = Chem.GetFormalCharge(mol)
    molH = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = SEED
    t0 = time.perf_counter()
    cid = AllChem.EmbedMolecule(molH, ps)
    t_embed += time.perf_counter() - t0
    if cid != 0:
        # one documented retry with random coords, still ONE conformer
        ps2 = AllChem.ETKDGv3()
        ps2.randomSeed = SEED
        ps2.useRandomCoords = True
        t0 = time.perf_counter()
        cid = AllChem.EmbedMolecule(molH, ps2)
        t_embed += time.perf_counter() - t0
        if cid != 0:
            status.append({**rec, "formal_charge": q, "outcome": "embed_failed",
                           "forcefield": ""})
            continue
        retry = True
    else:
        retry = False
    ff = "MMFF"
    t0 = time.perf_counter()
    try:
        r = AllChem.MMFFOptimizeMolecule(molH, maxIters=1000)
    except Exception:
        r = -1
    if r == -1:
        ff = "UFF"
        try:
            AllChem.UFFOptimizeMolecule(molH, maxIters=1000)
        except Exception:
            ff = "none"
    t_opt += time.perf_counter() - t0

    t0 = time.perf_counter()
    try:
        vals = {"Asphericity": Descriptors3D.Asphericity(molH),
                "Eccentricity": Descriptors3D.Eccentricity(molH),
                "InertialShapeFactor": Descriptors3D.InertialShapeFactor(molH),
                "NPR1": Descriptors3D.NPR1(molH), "NPR2": Descriptors3D.NPR2(molH),
                "PMI1": Descriptors3D.PMI1(molH), "PMI2": Descriptors3D.PMI2(molH),
                "PMI3": Descriptors3D.PMI3(molH),
                "RadiusOfGyration": Descriptors3D.RadiusOfGyration(molH),
                "SpherocityIndex": Descriptors3D.SpherocityIndex(molH),
                "PBF": rdMolDescriptors.CalcPBF(molH)}
    except Exception as e:
        status.append({**rec, "formal_charge": q, "outcome": f"core_failed:{e}",
                       "forcefield": ff})
        continue
    t_core += time.perf_counter() - t0
    rec.update({f"D3_{k}": float(v) for k, v in vals.items()})
    for k, (fn, n) in LONG.items():
        t0 = time.perf_counter()
        try:
            v = list(fn(molH))
        except Exception:
            v = [np.nan] * n
        t_long[k] += time.perf_counter() - t0
        if len(v) != n:
            v = (list(v) + [np.nan] * n)[:n]
        rec.update({f"{k}_{j}": float(v[j]) for j in range(n)})
    rows.append(rec)
    molH.SetProp("_Name", s)
    writer.write(molH)
    status.append({"canonical_smiles": s, "formal_charge": q,
                   "outcome": "ok_retry" if retry else "ok", "forcefield": ff})
    if (i + 1) % 100 == 0:
        p(f"  {i+1}/{len(need)}  {time.perf_counter()-t_all0:.1f}s")

if writer is not None:
    writer.close()
wall = time.perf_counter() - t_all0
p(f"\nfeaturisation wall clock: {wall:.1f} s for {len(need)} molecules "
  f"({1000*wall/max(len(need),1):.1f} ms/mol)")
p(f"  embed {t_embed:.1f}s  optimise {t_opt:.1f}s  core11 {t_core:.2f}s  "
  + "  ".join(f"{k} {v:.2f}s" for k, v in t_long.items()))

new = pd.DataFrame(rows)
if len(new):
    new = new.set_index("canonical_smiles")
desc = pd.concat([old, new]) if old is not None and len(new) else (new if len(new) else old)
desc = desc[~desc.index.duplicated()]
desc.to_parquet(PARQ)

st = pd.DataFrame(status)
keep_st = [c for c in ["canonical_smiles", "formal_charge", "outcome", "forcefield"]
           if c in st.columns]
st = st[keep_st] if len(st) else st
if os.path.exists(STAT) and len(st):
    st = pd.concat([pd.read_csv(STAT), st]).drop_duplicates("canonical_smiles")
if len(st):
    st.to_csv(STAT, index=False)
else:
    st = pd.read_csv(STAT)

st["charge_class"] = np.where(st["formal_charge"] < 0, "Anionic",
                              np.where(st["formal_charge"] > 0, "Cationic", "Neutral"))
p("\nembed outcome, all molecules:")
p(st["outcome"].value_counts().to_string())
p("\nembed success by charge class:")
tab = st.assign(ok=st["outcome"].str.startswith("ok")).groupby("charge_class")["ok"].agg(
    ["size", "sum", "mean"])
tab.columns = ["n", "n_ok", "rate"]
p(tab.round(4).to_string())
p("\nforcefield used, successes only:")
p(st[st["outcome"].str.startswith("ok")].groupby("charge_class")["forcefield"]
  .value_counts().to_string())

p(f"\n3D descriptor table: {desc.shape[0]} molecules x {desc.shape[1]} columns")
nonfin = (~np.isfinite(desc.values.astype(float))).mean(axis=0)
bad = pd.Series(nonfin, index=desc.columns)
p(f"columns with >5% non-finite: {int((bad > 0.05).sum())}")
if (bad > 0.05).any():
    p(bad[bad > 0.05].sort_values(ascending=False).head(30).round(3).to_string())
p(f"columns entirely constant: {int((desc.std(axis=0, skipna=True).fillna(0) <= 1e-12).sum())}")
json.dump({"wall_s": wall, "n_computed": len(need), "n_total": int(desc.shape[0]),
           "n_cols": int(desc.shape[1]), "seed": SEED,
           "core_cols": [f"D3_{k}" for k in CORE],
           "long_blocks": {k: v[1] for k, v in LONG.items()}},
          open(os.path.join(CACHE, "desc3d_meta.json"), "w"), indent=2)
p("cached -> " + PARQ)
log.close()
