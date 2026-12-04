"""
Full counts on the thyroid-axis datasets. No sampling this time: read every
row.

The Degitz file turned out to be more than a transthyretin set. It carries an
"enzyme" column, which means it is a multi-target screen across the
thyroid axis --- several endpoints in one file, each with its own compound
count. That matters, because the literature describes it only as "the largest
PFAS-TTR binding dataset", and the rest of it appears to be going unused.

Output is deliberately plain ASCII. The Windows console here is cp1252 and
will refuse anything else mid-print, which is how the first attempt died.
"""

import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DL = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl")
REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")
pd.set_option("display.width", 200)

# ------------------------------------------------------------------ Degitz
print("=" * 70)
print("Degitz thyroid PFAS screen")
print("=" * 70)
xl = pd.ExcelFile(DL / "degitz_thyroid.xlsx")

for sheet in ("Single Concentration", "Concentration Response"):
    df = xl.parse(sheet)
    print(f"\n--- {sheet}: {len(df):,} rows")
    print(f"    distinct compounds (DTXSID): {df['DTXSID'].nunique()}")
    print(f"    distinct CASRN             : {df['CASRN'].nunique()}")
    print(f"    assays / targets           : {df['enzyme'].nunique()}")
    print("\n    compounds per target:")
    per = (df.groupby("enzyme")
           .agg(compounds=("DTXSID", "nunique"), rows=("DTXSID", "size"))
           .sort_values("compounds", ascending=False))
    print(per.to_string())
    print(f"\n    concentration units: "
          f"{df['Conc_unit'].dropna().unique().tolist()}")
    print(f"    response units     : "
          f"{df['Resp_unit'].dropna().unique().tolist()}")
    if sheet == "Concentration Response":
        # A concentration-response sheet is the valuable one: it can yield a
        # potency value per compound rather than a single-dose percentage.
        print(f"\n    concentrations per compound-target "
              f"(this is what makes a curve fittable):")
        cc = (df.groupby(["enzyme", "DTXSID"])["Conc"].nunique()
              .groupby("enzyme").describe()[["count", "mean", "min", "max"]])
        print(cc.to_string())
    df.to_csv(REPORTS / f"15_degitz_{sheet.replace(' ', '_').lower()}.csv",
              index=False)

# ------------------------------------------------------------------ Zenodo
print("\n" + "=" * 70)
print("Zenodo hTTR PFAS compilation")
print("=" * 70)
zl = pd.ExcelFile(DL / "hTTR_PFAS_zenodo.xlsx")
zd = zl.parse("Dataset")
print(f"  rows {len(zd):,}   cols {len(zd.columns)}")
print(f"  columns: {[str(c) for c in zd.columns]}")
for c in zd.columns:
    nn = zd[c].notna().sum()
    print(f"    {str(c)[:48]:50s} non-null {nn:>5}   distinct {zd[c].nunique():>5}")
print("\n  first 6 rows:")
print(zd.head(6).to_string())
zd.to_csv(REPORTS / "15_zenodo_httr.csv", index=False)

try:
    refs = zl.parse("References")
    print(f"\n  References sheet: {len(refs)} rows -> that is the number of"
          f" independent studies pooled, which is the number that matters for"
          f" clustering, not the row count.")
except Exception as exc:
    print(f"  references: {exc}")

# ------------------------------------------------------------------ AEX
print("\n" + "=" * 70)
print("EPA anion-exchange selectivity")
print("=" * 70)
al = pd.ExcelFile(DL / "AEX_PFAS_figure_data_V1.xlsx")
print(f"  sheets ({len(al.sheet_names)}): {al.sheet_names}")
for sh in al.sheet_names[:10]:
    try:
        df = al.parse(sh)
    except Exception as exc:
        print(f"  [{sh}] failed: {exc}")
        continue
    print(f"\n  [{sh}]  {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"     columns: {[str(c)[:30] for c in df.columns][:16]}")
