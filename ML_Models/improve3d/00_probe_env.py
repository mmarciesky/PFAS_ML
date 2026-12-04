"""00_probe_env.py -- what this environment can compute, and how fast, for 3D.

Timing probe on a handful of real rows so the cost of the optional long 3D blocks
(AUTOCORR3D, RDF, MORSE, WHIM, GETAWAY) is measured before committing to them.
Writes _out/00_probe.txt
"""
import os, sys, time, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "_out")
os.makedirs(OUT, exist_ok=True)
log = open(os.path.join(OUT, "00_probe.txt"), "w", encoding="utf-8")


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.write(s + "\n")
    log.flush()


import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdMolDescriptors
RDLogger.DisableLog("rdApp.*")
import sklearn, xgboost

p("rdkit", rdkit.__version__, "| numpy", np.__version__,
  "| sklearn", sklearn.__version__, "| xgboost", xgboost.__version__)
p("Descriptors3D members:", sorted(n for n in dir(Descriptors3D) if not n.startswith("_")))
for fn in ["CalcPBF", "CalcAUTOCORR3D", "CalcRDF", "CalcMORSE", "CalcWHIM",
           "CalcGETAWAY", "CalcNumAtomStereoCenters"]:
    p(f"  rdMolDescriptors.{fn}: {hasattr(rdMolDescriptors, fn)}")

ML = r"C:\Users\nateb\Documents\ML"
df = pd.read_csv(os.path.join(ML, "Data", "main_table.csv"), low_memory=False)
p("\nmain_table rows", len(df), "cols", len(df.columns))
for c in ["canonical_smiles", "Inchikey", "Charge", "Solvent", "headgroup",
          "dipole_moment_debye", "reduction_potential_V_vs_SHE"]:
    p(f"  has {c}: {c in df.columns}")

# charge-class breakdown of the two gated sets, straight from main_table
def fc(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return np.nan if m is None else Chem.GetFormalCharge(m)

uniq_smi = df["canonical_smiles"].dropna().drop_duplicates()
p("\nunique canonical_smiles in main_table:", len(uniq_smi))

# --- timing probe: embed + optimise + descriptor blocks, 12 molecules spanning charge
probe = []
seen = set()
for s in uniq_smi:
    c = fc(s)
    if c in (0, -1) and (c, len(seen)) and c not in seen or len(probe) < 12:
        probe.append(s)
    if len(probe) >= 12:
        break
p("probe set size", len(probe))

BLOCKS = {
    "AUTOCORR3D": rdMolDescriptors.CalcAUTOCORR3D,
    "RDF": rdMolDescriptors.CalcRDF,
    "MORSE": rdMolDescriptors.CalcMORSE,
    "WHIM": rdMolDescriptors.CalcWHIM,
    "GETAWAY": rdMolDescriptors.CalcGETAWAY,
}

t_embed = t_opt = 0.0
block_t = {k: 0.0 for k in BLOCKS}
block_len = {}
block_nan = {k: 0 for k in BLOCKS}
core_t = 0.0
n_ok = 0
for s in probe:
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        continue
    mol = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = 0xC0FFEE
    t0 = time.perf_counter()
    cid = AllChem.EmbedMolecule(mol, ps)
    t_embed += time.perf_counter() - t0
    if cid != 0:
        p("  embed failed:", s)
        continue
    t0 = time.perf_counter()
    try:
        r = AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    except Exception:
        r = -1
    if r == -1:
        AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    t_opt += time.perf_counter() - t0
    n_ok += 1
    t0 = time.perf_counter()
    _ = [Descriptors3D.Asphericity(mol), Descriptors3D.Eccentricity(mol),
         Descriptors3D.InertialShapeFactor(mol), Descriptors3D.NPR1(mol),
         Descriptors3D.NPR2(mol), Descriptors3D.PMI1(mol), Descriptors3D.PMI2(mol),
         Descriptors3D.PMI3(mol), Descriptors3D.RadiusOfGyration(mol),
         Descriptors3D.SpherocityIndex(mol), rdMolDescriptors.CalcPBF(mol)]
    core_t += time.perf_counter() - t0
    for k, f in BLOCKS.items():
        t0 = time.perf_counter()
        try:
            v = list(f(mol))
        except Exception as e:
            v = []
        block_t[k] += time.perf_counter() - t0
        block_len[k] = len(v)
        block_nan[k] += int(sum(1 for x in v if not np.isfinite(x)))

p(f"\nembedded ok {n_ok}/{len(probe)}")
if n_ok:
    p(f"  embed      {1000*t_embed/n_ok:7.1f} ms/mol")
    p(f"  optimise   {1000*t_opt/n_ok:7.1f} ms/mol")
    p(f"  core 11    {1000*core_t/n_ok:7.2f} ms/mol")
    for k in BLOCKS:
        p(f"  {k:<11s}{1000*block_t[k]/n_ok:7.2f} ms/mol  len={block_len.get(k)}  "
          f"nonfinite={block_nan[k]}/{n_ok*max(block_len.get(k,1),1)}")
log.close()
