"""
A3 -- count the fluorinated slice of SurfPro, with the OECD-2021 PFAS rule and
the longest perfluoro-carbon run. This is the script behind the SurfPro numbers
in AGENT_REVIEW.md section 2.2a.

Setup:
    git clone https://github.com/BigChemistry-RobotLab/SurfPro
    set DATA below to the cloned repo's data/ directory
License of the data: CC BY-NC-SA 4.0 (see LICENSE.md in the repo).
"""
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

DATA = r"C:\path\to\SurfPro\data"      # <-- edit

def n_fluorine(s):
    m = Chem.MolFromSmiles(s)
    return -1 if m is None else sum(1 for a in m.GetAtoms() if a.GetSymbol() == "F")

def oecd_pfas_and_chain(s):
    """OECD 2021: at least one fully fluorinated CH3 or CH2 carbon.
    Also returns the longest connected run of such carbons."""
    m = Chem.MolFromSmiles(s)
    if m is None:
        return False, 0
    perf = set()
    for a in m.GetAtoms():
        if a.GetSymbol() != "C" or a.GetTotalNumHs() > 0:
            continue
        nbr = list(a.GetNeighbors())
        if any(b.GetSymbol() in ("Cl", "Br", "I") for b in nbr):
            continue
        nF = sum(1 for b in nbr if b.GetSymbol() == "F")
        nonF = [b for b in nbr if b.GetSymbol() != "F"]
        if (nF == 3 and len(nonF) <= 1) or (nF == 2 and len(nonF) <= 2):
            perf.add(a.GetIdx())
    if not perf:
        return False, 0
    adj = {i: [b.GetIdx() for b in m.GetAtomWithIdx(i).GetNeighbors()
               if b.GetIdx() in perf] for i in perf}
    best, seen = 0, set()
    for i in perf:
        if i in seen:
            continue
        stack, size = [i], 0
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k); size += 1
            stack.extend(adj[k])
        best = max(best, size)
    return True, best

lit = pd.read_csv(f"{DATA}/surfpro_literature.csv")
tr = pd.read_csv(f"{DATA}/surfpro_train.csv").drop(columns=["fold"])
te = pd.read_csv(f"{DATA}/surfpro_test.csv")
full = pd.concat([tr, te], ignore_index=True)

for name, d in [("literature", lit), ("train+test", full)]:
    d = d.copy()
    d["nF"] = [n_fluorine(s) for s in d.SMILES]
    res = [oecd_pfas_and_chain(s) for s in d.SMILES]
    d["pfas"] = [r[0] for r in res]
    d["chain"] = [r[1] for r in res]
    print("=" * 70)
    print(name, d.shape)
    print("  any F     ", int((d.nF > 0).sum()))
    print("  OECD PFAS ", int(d.pfas.sum()))
    print("  chain >=4 ", int((d.chain >= 4).sum()))
    print("  chain dist", d.loc[d.nF > 0, "chain"].value_counts().sort_index().to_dict())
    print("  nF dist   ", d.loc[d.nF > 0, "nF"].value_counts().sort_index().to_dict())
    for c in ["pCMC", "AW_ST_CMC", "Gamma_max", "Area_min", "Pi_CMC", "pC20"]:
        if c in d:
            print(f"    {c:12s} all {d[c].notna().sum():5d}   fluorinated "
                  f"{d.loc[d.nF > 0, c].notna().sum():4d}")
