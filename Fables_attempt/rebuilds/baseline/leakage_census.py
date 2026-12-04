"""Leakage census: for every endpoint, how much of the shipped test set was trained on.

Why this exists
---------------
A published model's reported accuracy is measured on the test set its authors
shipped. If some of those test molecules also sit in the training set, the
reported number is partly a memory test. We cannot change what was published,
but we can say exactly how much of each test set is compromised, and we can
score our own models both ways: once on the shipped test set, as the authors
did, and once with the compromised molecules removed.

This script does no modelling. It only looks at structures, and it writes one
file that every later scoring step reads, so that every model is judged against
the same test rows.

Three definitions of "the same molecule", from loose to strict
-------------------------------------------------------------
  exact      the SMILES strings match character for character
  canonical  the RDKit canonical SMILES match (catches the same molecule
             written two different ways, e.g. atom ordering)
  inchikey   the InChIKeys match (also folds together tautomer-level and
             some charge-notation differences)

A molecule can leak under a stricter test while passing a looser one, so the
counts only ever grow as you move down that list. We record all three and let
the protocol choose.

Output
------
  baseline/LEAKAGE_CENSUS.csv    one row per endpoint, the counts
  baseline/TESTSET_MANIFEST.json the frozen record: for each endpoint, every
                                 test molecule and whether it is clean
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lib"))

import gnn_run  # noqa: F401  -- imported for the data-directory env vars it sets

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import endpoints as EP
import datasets as DS
import evaluate as EV

OUT_CSV = os.path.join(HERE, "LEAKAGE_CENSUS.csv")
OUT_JSON = os.path.join(HERE, "TESTSET_MANIFEST.json")


def canon(s):
    """Canonical SMILES, or None if RDKit cannot parse the string."""
    if not isinstance(s, str):
        return None
    m = Chem.MolFromSmiles(s)
    return None if m is None else Chem.MolToSmiles(m)


def ikey(s):
    """InChIKey, or None. Wrapped because InChI generation can fail on odd valences."""
    if not isinstance(s, str):
        return None
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        k = Chem.MolToInchiKey(m)
    except Exception:
        return None
    return k or None


def tier_counts(smiles):
    """How many of these molecules are fluorinated, and how many are run>=4 PFAS."""
    nF = np.array([EV.n_fluorine(s) for s in smiles])
    r4 = np.array([EV.longest_pf_run(s) >= 4 if nF[i] else False
                   for i, s in enumerate(smiles)])
    return int(len(smiles)), int((nF > 0).sum()), int(r4.sum())


def census_one(key, spec):
    """Return (row, manifest_entry) for one endpoint, or (None, None) if unusable."""
    df = DS.load(key, spec)

    split_origin = "shipped"
    if (df.split == "train").sum() == 0:
        # Mirrors gnn_run.run exactly, so the census describes the same split the
        # models were trained on. Labelled OURS so it is never mistaken for a
        # published comparison.
        from sklearn.model_selection import train_test_split as _tts
        from sklearn.model_selection import GroupShuffleSplit
        if "family" in df.columns and df.family.nunique() > 3:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
            itr, ite = next(gss.split(df, groups=df.family))
            split_origin = "OURS: leave-family-out over %d families" % df.family.nunique()
        else:
            itr, ite = _tts(np.arange(len(df)), test_size=0.25, random_state=0)
            split_origin = "OURS: random 75/25, seed 0"
        df.loc[df.index[itr], "split"] = "train"
        df.loc[df.index[ite], "split"] = "test"

    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    if len(te) < 2:
        return None, None

    tr_s = list(tr.smiles)
    te_s = list(te.smiles)

    # Build the three identity keys once per molecule.
    tr_c = [canon(s) for s in tr_s]
    te_c = [canon(s) for s in te_s]
    tr_k = [ikey(s) for s in tr_s]
    te_k = [ikey(s) for s in te_s]

    set_exact = set(tr_s)
    set_canon = set(x for x in tr_c if x)
    set_ikey = set(x for x in tr_k if x)

    leak_exact = np.array([s in set_exact for s in te_s])
    leak_canon = np.array([(c is not None and c in set_canon) for c in te_c])
    leak_ikey = np.array([(k is not None and k in set_ikey) for k in te_k])

    # Strictness is cumulative: anything caught by a looser test is also leaked.
    leak_canon = leak_canon | leak_exact
    leak_ikey = leak_ikey | leak_canon

    n_all, n_f, n_r4 = tier_counts(te_s)
    clean = ~leak_ikey
    c_all, c_f, c_r4 = tier_counts([s for s, k in zip(te_s, clean) if k])

    row = dict(
        endpoint=key,
        split_origin=split_origin,
        n_train=len(tr),
        n_test=n_all,
        n_test_distinct=len(set(te_c) - {None}),
        unparseable=int(sum(1 for c in te_c if c is None)),
        leak_exact_records=int(leak_exact.sum()),
        leak_canon_records=int(leak_canon.sum()),
        leak_ikey_records=int(leak_ikey.sum()),
        leak_ikey_pct=round(100.0 * leak_ikey.sum() / n_all, 2),
        test_fluorinated=n_f,
        test_run4=n_r4,
        clean_n=c_all,
        clean_fluorinated=c_f,
        clean_run4=c_r4,
        pub_r2=spec.get("pub_r2"),
        pub_rmse=spec.get("pub_rmse"),
        unit=spec.get("unit"),
    )

    entry = dict(
        split_origin=split_origin,
        n_train=len(tr),
        n_test=n_all,
        smiles=te_s,
        canonical=te_c,
        inchikey=te_k,
        leak_exact=[bool(x) for x in leak_exact],
        leak_canonical=[bool(x) for x in leak_canon],
        leak_inchikey=[bool(x) for x in leak_ikey],
    )
    return row, entry


def main():
    only = sys.argv[1:] or None
    rows, manifest = [], {}
    for key, spec in sorted(EP.ENDPOINTS.items(), key=lambda kv: kv[1].get("order", 99)):
        if only and key not in only:
            continue
        print("=== %s" % key, flush=True)
        try:
            row, entry = census_one(key, spec)
        except Exception as e:
            print("    SKIPPED: %s: %s" % (type(e).__name__, e), flush=True)
            continue
        if row is None:
            print("    test set too small to score", flush=True)
            continue
        rows.append(row)
        manifest[key] = entry
        print("    test=%d  leaked(inchikey)=%d (%.1f%%)  clean=%d  "
              "clean fluorinated=%d  clean run>=4=%d"
              % (row["n_test"], row["leak_ikey_records"], row["leak_ikey_pct"],
                 row["clean_n"], row["clean_fluorinated"], row["clean_run4"]),
              flush=True)

    if not rows:
        print("nothing to write")
        return

    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUT_CSV, index=False)
    with open(OUT_JSON, "w") as fh:
        json.dump(manifest, fh)
    print("\nwrote %s  (%d endpoints)" % (OUT_CSV, len(tbl)))
    print("wrote %s" % OUT_JSON)
    cols = ["endpoint", "n_test", "leak_exact_records", "leak_canon_records",
            "leak_ikey_records", "leak_ikey_pct", "clean_n",
            "test_fluorinated", "clean_fluorinated", "test_run4", "clean_run4"]
    print()
    print(tbl[cols].to_string(index=False))


if __name__ == "__main__":
    main()
