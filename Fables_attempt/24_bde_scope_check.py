"""Settle one question that reorders the whole endpoint ranking.

The auditor, reading a memory summary rather than the data, concluded that the
BDE model is "a C-F model tuned for intra-molecular ranking, not an absolute
C-H predictor". If that is right, then k(OH) via Evans-Polanyi is unavailable
-- Evans-Polanyi needs C-H bond dissociation energies on a common absolute
scale across molecules -- and three of the four agents' single best target
collapses.

It is a fair question and it is answerable from the training data rather than
by inference. Two things decide it:

1. **Which bonds are in the training set?** If C-H bonds are present in
   quantity, the model has seen the chemistry Evans-Polanyi needs.
2. **Is the target an absolute energy or a within-molecule rank?** If the
   labels are absolute BDEs in kcal/mol spanning a wide range across
   molecules, the model is an absolute predictor whatever anyone finds most
   useful about its output.

Note the distinction the auditor collapsed: "what matters to Nate is which
C-F bond is weakest" is a statement about which *output* he uses, not about
what the model was trained to predict. A model can be trained on absolute
energies and still be used for ranking.
"""

import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA = Path(r"C:\Users\nateb\Documents\ML\Data")
pd.set_option("display.width", 220)

for name in ("Training_Val_BDE_data.csv", "BDE_Table.csv"):
    p = DATA / name
    if not p.exists():
        print(f"MISSING {name}")
        continue
    df = pd.read_csv(p, low_memory=False)
    print("=" * 74)
    print(f"{name}   rows {len(df):,}   columns {len(df.columns)}")
    print("=" * 74)
    print(f"  columns: {list(df.columns)[:22]}")

    # ---------------------------------------------- what is the label?
    numeric = [c for c in df.columns
               if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().sum() > 10]
    print("\n  numeric columns and their ranges:")
    for c in numeric[:14]:
        v = df[c].dropna()
        print(f"      {str(c)[:34]:36s} n={len(v):>7,}  "
              f"{v.min():>10.3f} to {v.max():>10.3f}   mean {v.mean():>8.3f}")

    # ---------------------------------------------- which bonds?
    # Look for an explicit bond-type column first.
    bond_cols = [c for c in df.columns
                 if re.search(r"bond|type|atom|elem|frag|broken", str(c), re.I)]
    print(f"\n  bond/fragment-ish columns: {bond_cols[:12]}")
    for c in bond_cols[:6]:
        vc = df[c].astype(str).value_counts()
        if 1 < len(vc) <= 60:
            print(f"\n      {c}  ({len(vc)} distinct):")
            for k, n in vc.head(18).items():
                print(f"          {str(k)[:40]:42s} {n:>7,}")

    # ---------------------------------------------- infer bond type from SMILES
    # If parent and fragment SMILES are present, the element pair of the broken
    # bond can be inferred from which atoms the fragments gained.
    sm = [c for c in df.columns if re.search(r"smiles", str(c), re.I)]
    print(f"\n  smiles columns: {sm}")
    if sm:
        print(f"  unique parent structures: {df[sm[0]].nunique():,}")

    # Count hydrogens present in the parent set at all -- a C-F-only dataset
    # built from perfluorinated parents would be nearly H-free.
    if sm:
        s = df[sm[0]].dropna().astype(str)
        has_h = s.str.contains(r"\[?[CcNnOoSs]H", regex=True) | s.str.contains("H", regex=False)
        print(f"  parent SMILES containing an explicit H: {int(has_h.sum()):,}"
              f" of {len(s):,}")
    print()
