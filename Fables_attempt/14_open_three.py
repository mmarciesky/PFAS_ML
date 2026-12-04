"""
Open three files we already hold or can fetch, and report what is actually in
them. No modelling. The question each time is the same: how many compounds,
what is the label, and is there a structure attached?

1. degitz_thyroid.xlsx  --- already downloaded. The literature calls this the
   largest PFAS-transthyretin binding set that exists, and almost every
   published PFAS-TTR QSAR is instead built on Weiss et al.'s 24 compounds.
   If that is right, this file is the most under-used dataset in the
   catalogue.

2. The Zenodo hTTR compilation (10.5281/zenodo.17279729), 38 kB, literature-
   collected binding affinities.

3. AEX_PFAS_figure_data_V1.xlsx --- 20.5 MB of EPA anion-exchange selectivity
   data. Too large for the file reader, so we go through pandas and look at
   sheet names and shapes before anything else.
"""

import urllib.request
from pathlib import Path

import pandas as pd

DL = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl")
UA = {"User-Agent": "Mozilla/5.0 (research)"}


def survey(path, note, max_sheets=12):
    print("\n" + "=" * 70)
    print(f"{path.name}   ({path.stat().st_size / 1e6:.2f} MB)")
    print(note)
    print("=" * 70)
    try:
        xl = pd.ExcelFile(path)
    except Exception as exc:
        print(f"  could not open: {exc}")
        return
    print(f"  sheets ({len(xl.sheet_names)}): {xl.sheet_names[:max_sheets]}")
    for sh in xl.sheet_names[:max_sheets]:
        try:
            df = xl.parse(sh, nrows=400)
        except Exception as exc:
            print(f"\n  [{sh}] parse failed: {exc}")
            continue
        print(f"\n  [{sh}]  {df.shape[0]} rows read x {df.shape[1]} cols")
        cols = list(df.columns)
        print(f"     columns: {cols[:18]}")
        # Anything that looks like an identifier or a structure is the thing
        # that decides whether this dataset is usable at all.
        ident = [c for c in cols if any(
            k in str(c).lower() for k in
            ("smiles", "cas", "dtxsid", "inchi", "name", "chemical", "compound",
             "substance", "preferred"))]
        if ident:
            print(f"     identifier-ish: {ident}")
            for c in ident[:3]:
                vals = df[c].dropna().astype(str).unique()[:4]
                print(f"        {c}: {list(vals)}")
        label = [c for c in cols if any(
            k in str(c).lower() for k in
            ("ic50", "ec50", "ac50", "kd", "ki", "potency", "activity",
             "affinity", "rp", "binding", "effect", "conc", "hitc", "value",
             "selectiv", "kd_", "log"))]
        if label:
            print(f"     label-ish: {label[:12]}")
        if ident:
            key = ident[0]
            print(f"     distinct {key} in first {len(df)} rows: "
                  f"{df[key].nunique()}")


# ----------------------------------------------------------- 1. Degitz
p = DL / "degitz_thyroid.xlsx"
if p.exists():
    survey(p, "Degitz et al. --- reported as the largest PFAS-TTR binding set.")
else:
    print(f"MISSING: {p}")

# ----------------------------------------------------------- 2. Zenodo hTTR
z = DL / "hTTR_PFAS_zenodo.xlsx"
if not z.exists():
    # Zenodo serves the file directly off the record once we know the record id.
    for url in (
        "https://zenodo.org/records/17279729/files/Dataset%20hTTR_PFAS_zenodo.xlsx?download=1",
        "https://zenodo.org/record/17279729/files/Dataset%20hTTR_PFAS_zenodo.xlsx?download=1",
    ):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                z.write_bytes(r.read())
            print(f"\ndownloaded {z.name} ({z.stat().st_size / 1e3:.1f} kB)")
            break
        except Exception as exc:
            print(f"\nzenodo attempt failed: {exc}")
if z.exists():
    survey(z, "Zenodo 10.5281/zenodo.17279729 --- literature compilation.")

# ----------------------------------------------------------- 3. AEX
a = DL / "AEX_PFAS_figure_data_V1.xlsx"
if a.exists():
    survey(a, "EPA anion-exchange selectivity (10.23719/1529095).", max_sheets=8)
