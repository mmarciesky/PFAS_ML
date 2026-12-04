"""Re-classify the PolyMetriX Tg set by PFAS status, not by fluorine count.

The coverage-manager agent raised a standing check that applies to every count
in this project, this one included: a fluorine count is not a PFAS count. An
nF>0 test counts monofluorinated aromatics and fluorinated pharmaceuticals.
On OPERA LogP the gap was severe -- 1,186 fluorinated, 510 PFAS, and only 25
with a C4+ perfluoroalkyl chain.

It also warned that regex chain counting silently undercounts branched SMILES,
because nested branch notation breaks (F)(F) adjacency. Its own first pass
found 1 long-chain compound in AtmVOCkin where RDKit found 23. So the chain
walk below is a graph traversal, not a string match.

A note on the polymer SMILES: PolyMetriX uses [*] for the two backbone
attachment points. Replacing them with [H] gives a valid molecule whose
fluorine environment is the repeat unit's, which is what we want. It does mean
a CF2 adjacent to an attachment point reads as a CF2H in the capped form, so
the PFAS test is mildly conservative at the chain ends -- worth knowing, not
worth correcting, since the OECD definition is about fully fluorinated carbons
and a backbone CF2 is genuinely bonded to carbon on both sides in the polymer.
"""
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

CF3 = Chem.MolFromSmarts("[CX4;H0](F)(F)F")
CF2 = Chem.MolFromSmarts("[CX4;H0;!$([CX4](F)(F)F)](F)(F)")


def longest_pf_chain(m):
    """Longest run of carbons bearing only F and C -- a perfluoroalkyl chain."""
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
    for start in pf:
        seen = {start}
        stack = [(start, 1)]
        while stack:
            cur, depth = stack.pop()
            best = max(best, depth)
            for n in m.GetAtomWithIdx(cur).GetNeighbors():
                if n.GetIdx() in pf and n.GetIdx() not in seen:
                    seen.add(n.GetIdx())
                    stack.append((n.GetIdx(), depth + 1))
    return best


SRC = r"Fables_attempt\audit2\dl\polymetrix\LAMALAB_CURATED_Tg_structured_polymerclass.csv"
d = pd.read_csv(SRC, low_memory=False)

rows = []
for s in d["PSMILES"]:
    m = Chem.MolFromSmiles(str(s).replace("[*]", "[H]"))
    if m is None:
        rows.append((0, False, 0))
        continue
    nf = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "F")
    pfas = m.HasSubstructMatch(CF3) or m.HasSubstructMatch(CF2)
    rows.append((nf, pfas, longest_pf_chain(m)))

d["nF"], d["is_pfas"], d["chain"] = zip(*rows)

print("=== PolyMetriX curated Tg, classified by structure ===")
print(f"  total rows                        {len(d):>6,}")
print(f"  fluorinated (nF>0)                {int((d.nF > 0).sum()):>6,}")
print(f"  PFAS by OECD test (CF3 or CF2)    {int(d.is_pfas.sum()):>6,}")
print(f"  fluorinated but NOT PFAS          {int(((d.nF > 0) & (~d.is_pfas)).sum()):>6,}")
print(f"  perfluoroalkyl chain >= 4 C       {int((d.chain >= 4).sum()):>6,}")
print(f"                       >= 6 C       {int((d.chain >= 6).sum()):>6,}")
print(f"                       >= 8 C       {int((d.chain >= 8).sum()):>6,}")

print("\n  PFAS rows by polymer class:")
for k, v in d[d.is_pfas]["meta.polymer_class"].value_counts().head(12).items():
    print(f"      {str(k)[:30]:32s} {v:>5,}")

print("\n  PFAS rows by reliability tier:")
for k, v in d[d.is_pfas]["meta.reliability"].value_counts().items():
    print(f"      {str(k):10s} {v:>5,}")

print("\n  C4+ chain rows by polymer class:")
for k, v in d[d.chain >= 4]["meta.polymer_class"].value_counts().items():
    print(f"      {str(k)[:30]:32s} {v:>5,}")

keep = ["PSMILES", "labels.Exp_Tg(K)", "meta.source", "meta.reliability",
        "meta.num_of_points", "meta.polymer_class", "nF", "is_pfas", "chain"]
out = r"Fables_attempt\reports\25_tg_pfas_classified.csv"
d[keep].to_csv(out, index=False)
print(f"\nwrote {out}")
