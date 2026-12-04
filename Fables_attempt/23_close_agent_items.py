"""Close three open items the agents could not reach, because their sandbox
proxy refused the hosts. All three were described as "one afternoon's
download-and-grep".

1. DyeData206 — experimental organic redox potentials. The industrial agent
   judged this the second-best electrochemical find after the perfluoroalkyl
   halide set, *conditional on the fluorinated count*, reasoning that cationic
   dyes often carry CF3 and PF6/BF4 counter-ions. Note that counter-ions are a
   trap here: PF6 and BF4 are electrolyte, not dye, so fluorine in the salt
   must not be counted as fluorine in the molecule.

2. OpenPoly — experimental polymer Tg, Tm and **Td**. Td is the one polymer
   endpoint where the BDE model has a first-principles claim: decomposition
   onset is initiated by homolysis of the weakest bond. The agent called this
   the second-best BDE argument in its domain and could not get the count.

3. Both agents warned that record counts are not compound counts, so count
   unique structures.
"""

import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DL = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl\counts")
REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")
pd.set_option("display.width", 220)


def n_fluorine(smi):
    """Count fluorine in a SMILES, bracket-aware so Fe is never counted."""
    if not isinstance(smi, str) or not smi:
        return 0
    n = 0
    for b in re.findall(r"\[([^\]]*)\]", smi):
        n += len(re.findall(r"(?<![A-Za-z])F(?![a-z])", b))
    n += len(re.findall(r"(?<![A-Za-z])F(?![a-z])", re.sub(r"\[[^\]]*\]", "", smi)))
    return n


def strip_counterions(smi):
    """Keep only the largest covalent fragment.

    A dye measured in TBAPF6 may be written with its counter-ion. The
    fluorine in PF6 or BF4 belongs to the supporting electrolyte, not to the
    molecule whose redox potential we are modelling, so counting it would
    manufacture a fluorinated set that does not exist.
    """
    if not isinstance(smi, str) or not smi:
        return smi
    parts = smi.split(".")
    return max(parts, key=len) if len(parts) > 1 else smi


# ------------------------------------------------------------- DyeData206
print("=" * 72)
print("DyeData206 — experimental organic redox potentials")
print("=" * 72)
dd = pd.read_csv(DL / "DyeData206.csv")
print(f"  rows {len(dd)}   columns ({len(dd.columns)}):")
for c in dd.columns:
    nn = dd[c].notna().sum()
    print(f"      {str(c)[:46]:48s} non-null {nn:>4}  distinct {dd[c].nunique():>4}")

sc = next((c for c in dd.columns if "smiles" in str(c).lower()), None)
print(f"\n  smiles column: {sc}")
if sc:
    dd["main"] = dd[sc].map(strip_counterions)
    dd["n_F_all"] = dd[sc].map(n_fluorine)
    dd["n_F_dye"] = dd["main"].map(n_fluorine)
    print(f"  rows with SMILES          {dd[sc].notna().sum()}")
    print(f"  UNIQUE dye structures     {dd['main'].nunique()}")
    print(f"\n  fluorine counted INCLUDING counter-ions : "
          f"{int((dd['n_F_all'] > 0).sum())} rows, "
          f"{dd.loc[dd['n_F_all'] > 0, 'main'].nunique()} unique")
    print(f"  fluorine in the DYE only (correct)      : "
          f"{int((dd['n_F_dye'] > 0).sum())} rows, "
          f"{dd.loc[dd['n_F_dye'] > 0, 'main'].nunique()} unique")
    gap = int((dd['n_F_all'] > 0).sum()) - int((dd['n_F_dye'] > 0).sum())
    print(f"  difference (counter-ion fluorine only)  : {gap} rows"
          f"   <- would have been a false positive")
    flu = dd[dd["n_F_dye"] > 0]
    if len(flu):
        print(f"\n  F per dye: {dict(sorted(Counter(flu['n_F_dye']).items()))}")
    # Which rows carry usable potentials?
    pot = [c for c in dd.columns if re.search(r"e_?ox|e_?red|potential", str(c), re.I)]
    print(f"\n  potential columns: {pot}")
    for c in pot:
        v = pd.to_numeric(dd[c], errors="coerce")
        fv = pd.to_numeric(flu[c], errors="coerce") if len(flu) else v.iloc[0:0]
        print(f"      {str(c)[:38]:40s} all {v.notna().sum():>4}"
              f"   fluorinated {fv.notna().sum():>3}")
    qual = [c for c in dd.columns if re.search(r"qual|grade|conf", str(c), re.I)]
    if qual:
        print(f"\n  quality columns: {qual}")
        for c in qual:
            print(f"      {c}: {dd[c].value_counts().head(6).to_dict()}")
    dd.to_csv(REPORTS / "23_dyedata206_flagged.csv", index=False)

# ------------------------------------------------------------- OpenPoly
print("\n" + "=" * 72)
print("OpenPoly — experimental polymer Tg / Tm / Td")
print("=" * 72)
xl = pd.ExcelFile(DL / "openpoly_experiment_polymer_data.xlsx")
print(f"  sheets: {xl.sheet_names}")
for sh in xl.sheet_names[:4]:
    op = xl.parse(sh)
    print(f"\n  [{sh}]  rows {len(op):,}  cols {len(op.columns)}")
    print(f"     columns: {[str(c)[:26] for c in op.columns][:18]}")
    psm = next((c for c in op.columns
                if re.search(r"smiles|psmiles", str(c), re.I)), None)
    if psm is None:
        continue
    op["n_F"] = op[psm].map(n_fluorine)
    print(f"     structure column: {psm}")
    print(f"     UNIQUE structures {op[psm].nunique():,}"
          f"   FLUORINATED {int((op['n_F'] > 0).sum()):,}"
          f"   unique fluorinated {op.loc[op['n_F'] > 0, psm].nunique():,}")
    for c in op.columns:
        if re.search(r"\b(tg|tm|td)\b|decompos|glass|melt", str(c), re.I):
            v = pd.to_numeric(op[c], errors="coerce")
            fv = pd.to_numeric(op.loc[op["n_F"] > 0, c], errors="coerce")
            if v.notna().sum():
                print(f"       {str(c)[:34]:36s} all {v.notna().sum():>6,}"
                      f"   FLUORINATED {fv.notna().sum():>5,}"
                      f"   range {v.min():.0f} to {v.max():.0f}")
    op.to_csv(REPORTS / f"23_openpoly_{sh.replace(' ', '_')[:24]}.csv", index=False)

print("\nwrote 23_* tables to reports/")
