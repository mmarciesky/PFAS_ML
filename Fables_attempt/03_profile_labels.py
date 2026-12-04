"""
03_profile_labels.py  --  What endpoint labels are actually on this machine?

The minimum detectable effect depends on the labels, not on the features. So
before computing it I have to know what the label sets contain: how many
molecules, which species and route, whether a numeric endpoint exists, and
whether the same molecule appears more than once. Repeats matter most -- they
are the only direct measurement of how noisy the labels are.

This script reads the RAW public datasets only. It opens no notebook and no
derived result file. It changes nothing.

Writes reports/03_labels.txt
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ML   = Path(r"C:\Users\nateb\Documents\ML")
TOX  = ML / "Toxicology_Model" / "Data"
HERE = ML / "Fables_attempt"
(HERE / "reports").mkdir(parents=True, exist_ok=True)

LINES = []
def say(s=""):
    print(s, flush=True)
    LINES.append(str(s))

CANDIDATES = [
    "Acute_Oral_Toxicity.xlsx",
    "MOES.xlsx",
    "rats_dataset.xlsx",
    "mice_dataset.xlsx",
    "Data_3.xlsx",
    "ldtoxdb-classified.csv",
    "pfas8k-classified.csv",
    "LD50_combined_smiles.csv",
]

SMILES_HINTS = ("smiles", "canonical", "structure")
LABEL_HINTS  = ("ld50", "pld50", "log", "dose", "value", "toxicity", "tox")


def load(p):
    if p.suffix.lower() in (".xlsx", ".xls", ".xlsm"):
        return pd.read_excel(p)
    return pd.read_csv(p, low_memory=False)


for name in CANDIDATES:
    p = TOX / name
    say("=" * 78)
    say(name)
    say("=" * 78)
    if not p.exists():
        say("  MISSING")
        say()
        continue
    try:
        df = load(p)
    except Exception as e:
        say(f"  FAILED to read: {type(e).__name__}: {e}")
        say()
        continue

    say(f"  shape                 {df.shape[0]} rows x {df.shape[1]} cols")
    say(f"  columns               {list(df.columns)[:30]}")

    smi_cols = [c for c in df.columns if any(h in str(c).lower() for h in SMILES_HINTS)]
    lab_cols = [c for c in df.columns if any(h in str(c).lower() for h in LABEL_HINTS)]
    say(f"  structure-like cols   {smi_cols}")
    say(f"  label-like cols       {lab_cols}")

    # numeric label columns, with spread -- the spread sets the scale the MDE
    # has to be judged against
    for c in lab_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        n = int(s.notna().sum())
        if n >= 20:
            say(f"      {str(c)[:34]:34s} n={n:>6}  "
                f"mean {s.mean():8.3f}  sd {s.std():7.3f}  "
                f"min {s.min():9.3f}  max {s.max():9.3f}")

    # species / route columns, if the file names them
    for c in df.columns:
        lc = str(c).lower()
        if any(h in lc for h in ("species", "route", "organism", "strain", "assay", "endpoint")):
            vc = df[c].astype(str).value_counts().head(6).to_dict()
            say(f"  {str(c)[:20]:20s} top values {vc}")

    # duplicate structures = replicate measurements = label noise, measurable
    if smi_cols:
        key = smi_cols[0]
        nun = df[key].nunique(dropna=True)
        say(f"  unique {str(key)[:14]:14s} {nun}  (rows {len(df)}; "
            f"{len(df)-nun} repeat rows)")
        if lab_cols:
            lc = None
            for c in lab_cols:
                if pd.to_numeric(df[c], errors="coerce").notna().sum() > 20:
                    lc = c
                    break
            if lc is not None:
                g = df.assign(_v=pd.to_numeric(df[lc], errors="coerce")) \
                      .dropna(subset=[key, "_v"]).groupby(key)["_v"]
                sizes = g.size()
                rep = sizes[sizes >= 2]
                say(f"  replicate structures   {len(rep)} with >=2 measurements of '{lc}'")
                if len(rep) >= 10:
                    sd_within = g.std().loc[rep.index].dropna()
                    rng = (g.max() - g.min()).loc[rep.index].dropna()
                    say(f"      within-structure sd   median {sd_within.median():.3f}   "
                        f"mean {sd_within.mean():.3f}")
                    say(f"      within-structure range median {rng.median():.3f}   "
                        f"90th pct {np.percentile(rng, 90):.3f}")
    say()

(HERE / "reports" / "03_labels.txt").write_text("\n".join(LINES), encoding="utf-8")
say(f"wrote {HERE / 'reports' / '03_labels.txt'}")
