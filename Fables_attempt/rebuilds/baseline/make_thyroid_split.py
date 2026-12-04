"""Recover the published thyroid split from the paper's own supplementary file.

Until now thyroid_in_vitro used a random 75/25 split of 39 molecules, giving a
10-compound test set and a number that could not be compared with anything. The
split was never ours to invent: Evangelista et al. 2025 publish their own
assignment, and it is in Table S2 of Supplementary Materials S1.

That sheet carries, per compound: SMILES, the regression target (Log RP), the
three descriptors the published MLR model actually uses (piPC5, GGI9, AATSC0e),
a Status column reading Training / Test / Excluded, and the leverage threshold
for their applicability domain.

Two things improve at once. The split becomes the authors' own, so "we beat the
published model" is a like-for-like claim against their reported R2 0.81. And
the usable dataset grows from 39 molecules to 63, which takes the test set from
10 to 20 - still small, but no longer meaningless.

The five Excluded compounds are dropped, as the authors dropped them.

Writes baseline/thyroid_published.csv with columns:
    smiles, y, split, piPC5, GGI9, AATSC0e, casrn, paper_id
"""
import os
import sys

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.join(
    r"C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data",
    "T1_bio_thyroid_in_vitro", "si_download",
    "toxics-3726488_Revised_S1_AfterProofreading.xlsx")
OUT = os.path.join(HERE, "thyroid_published.csv")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else SI
    if not os.path.exists(src):
        raise SystemExit("supplementary file not found: %s" % src)

    d = pd.read_excel(src, sheet_name="Table S2", header=1)
    d = d.loc[:, ~d.columns.astype(str).str.startswith("Unnamed")]

    keep = ["ID", "CASRN", "SMILES", "Log RP", "piPC5", "GGI9", "AATSC0e", "Status"]
    d = d[keep].copy()
    d.columns = ["paper_id", "casrn", "smiles", "y", "piPC5", "GGI9", "AATSC0e", "status"]

    before = len(d)
    d = d[d.status.isin(["Training", "Test"])].copy()
    print("rows %d -> %d after dropping the authors' Excluded compounds"
          % (before, len(d)))

    d["y"] = pd.to_numeric(d.y, errors="coerce")
    for c in ("piPC5", "GGI9", "AATSC0e"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d.y.notna() & d.smiles.notna()].copy()

    # Canonicalise, and drop anything RDKit cannot read rather than carrying a
    # molecule the graph builder will silently fail on later.
    canon, bad = [], 0
    for s in d.smiles:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            canon.append(None)
            bad += 1
        else:
            canon.append(Chem.MolToSmiles(m))
    d["smiles"] = canon
    if bad:
        print("dropped %d structure(s) RDKit could not parse" % bad)
    d = d[d.smiles.notna()].copy()

    d["split"] = d.status.map({"Training": "train", "Test": "test"})

    # A duplicate structure across train and test would be leakage introduced by
    # canonicalisation, so check rather than assume.
    dup = set(d[d.split == "train"].smiles) & set(d[d.split == "test"].smiles)
    if dup:
        print("WARNING: %d structure(s) appear in both halves: %s"
              % (len(dup), sorted(dup)[:3]))
    else:
        print("no structure appears in both halves")

    out = d[["smiles", "y", "split", "piPC5", "GGI9", "AATSC0e", "casrn", "paper_id"]]
    out.to_csv(OUT, index=False)
    print("\n%s" % out.split.value_counts().to_string())
    print("y range %.3f to %.3f" % (out.y.min(), out.y.max()))
    print("wrote %s (%d rows)" % (OUT, len(out)))


if __name__ == "__main__":
    main()
