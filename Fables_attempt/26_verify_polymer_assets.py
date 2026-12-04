"""Verify PolyOmics and OpenPoly with the PFAS test, not a fluorine count.

The coverage-manager agent found its own copies of these two missing and so
marked them REPORTED rather than VERIFIED -- which mattered, because ten of
its fifteen "covered" use categories depend on them. It put the project's
coverage at 23% if they hold and 9% if they do not.

They are both on this machine. So the question is no longer whether they
exist; it is whether their fluorinated counts survive the PFAS test, as
OPERA LogP's did not (1,186 fluorinated, 510 PFAS, 25 with a C4+ chain).
"""
import os
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

CF3 = Chem.MolFromSmarts("[CX4;H0](F)(F)F")
CF2 = Chem.MolFromSmarts("[CX4;H0;!$([CX4](F)(F)F)](F)(F)")


def chain(m):
    pf = set()
    for a in m.GetAtoms():
        if a.GetSymbol() != "C" or a.GetTotalNumHs() > 0:
            continue
        nb = [n.GetSymbol() for n in a.GetNeighbors()]
        if nb.count("F") >= 2 and all(s in ("F", "C") for s in nb):
            pf.add(a.GetIdx())
    if not pf:
        return 0
    best = 0
    for s in pf:
        seen, stack = {s}, [(s, 1)]
        while stack:
            cur, d = stack.pop()
            best = max(best, d)
            for n in m.GetAtomWithIdx(cur).GetNeighbors():
                if n.GetIdx() in pf and n.GetIdx() not in seen:
                    seen.add(n.GetIdx())
                    stack.append((n.GetIdx(), d + 1))
    return best


def classify(series):
    nF, pf, ch, bad = [], [], [], 0
    for s in series:
        m = Chem.MolFromSmiles(str(s).replace("[*]", "[H]").replace("*", "[H]"))
        if m is None:
            nF.append(0); pf.append(False); ch.append(0); bad += 1
            continue
        nF.append(sum(1 for a in m.GetAtoms() if a.GetSymbol() == "F"))
        pf.append(m.HasSubstructMatch(CF3) or m.HasSubstructMatch(CF2))
        ch.append(chain(m))
    return nF, pf, ch, bad


def report(label, d, col):
    print(f"\n=== {label} ===")
    print(f"  rows {len(d):,}   unique {col} {d[col].nunique():,}")
    nF, pf, ch, bad = classify(d[col])
    d = d.assign(nF=nF, is_pfas=pf, chain=ch)
    u = d.drop_duplicates(subset=[col])
    print(f"  unparseable SMILES              {bad:>6,}")
    print(f"  fluorinated (nF>0), unique      {int((u.nF > 0).sum()):>6,}")
    print(f"  PFAS by OECD test, unique       {int(u.is_pfas.sum()):>6,}")
    print(f"  fluorinated non-PFAS, unique    {int(((u.nF > 0) & (~u.is_pfas)).sum()):>6,}")
    print(f"  C4+ perfluoroalkyl chain        {int((u.chain >= 4).sum()):>6,}")
    print(f"  C6+                             {int((u.chain >= 6).sum()):>6,}")
    print(f"  C8+                             {int((u.chain >= 8).sum()):>6,}")
    return d


ROOT = r"Fables_attempt\audit2\dl"

# --- PolyOmics -------------------------------------------------------------
p = os.path.join(ROOT, "redox", "PolyOmics_PFAS.csv")
d = pd.read_csv(p, low_memory=False)
print(f"PolyOmics columns: {list(d.columns)[:14]}")
sm = next((c for c in d.columns if "smile" in c.lower()), None)
if sm:
    out = report("PolyOmics (refractive index)", d, sm)
    ri = [c for c in d.columns if "refract" in c.lower() or c.lower() in ("ri", "n")]
    print(f"  refractive-index columns: {ri}")
    out.to_csv(r"Fables_attempt\reports\26_polyomics_classified.csv", index=False)
else:
    print("  no SMILES column found")

# --- OpenPoly --------------------------------------------------------------
p2 = os.path.join(ROOT, "counts", "openpoly_experiment_polymer_data.xlsx")
xl = pd.ExcelFile(p2)
print(f"\nOpenPoly sheets: {xl.sheet_names}")
for sheet in xl.sheet_names:
    s = xl.parse(sheet)
    sm2 = next((c for c in s.columns if "smile" in str(c).lower()), None)
    print(f"\n  -- sheet '{sheet}': {len(s):,} rows, {len(s.columns)} cols")
    print(f"     columns: {list(s.columns)[:12]}")
    if sm2 and len(s):
        report(f"OpenPoly / {sheet}", s, sm2)
