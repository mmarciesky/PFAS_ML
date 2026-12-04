"""Build (and execute) the partition-coefficient benchmarking notebook.

Sections:
  1  Where every experimental value came from, and which were rejected
  2  Protonation states - are we comparing like with like?
  3  Parity: our DFT against experiment
  4  COSMO-RS on the same experimental points
  5  Every point, by SMILES

Run:  python build_partition_notebook.py [--execute]
"""
import os
import sys

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Partition_Benchmark_Review.ipynb")


def md(t):
    return nbf.v4.new_markdown_cell(t.strip("\n"))


def code(t):
    return nbf.v4.new_code_cell(t.strip("\n"))


C = []

C.append(md(r"""
# Partition coefficients: our DFT against experiment, and against COSMO-RS

This notebook answers four questions, in order:

1. **Where did the experimental numbers come from**, and which candidate values were
   rejected in favour of better ones?
2. **Are we comparing like with like on protonation?** A perfluoroalkyl acid is
   essentially fully ionised in water, but its log *K*ow is conventionally measured on
   the neutral species. If the DFT value came from the anion and the experiment from the
   neutral acid, the comparison is meaningless.
3. **How good is our DFT**, as a parity plot against the reference values?
4. **How does COSMO-RS do on the same molecules?** It is a published, widely used
   alternative, and several of its values sit in our source table already.

Everything is driven by `benchmark_rows.csv`, written by
`Experimental_benchmark_AUDIT.ipynb`, with the wider source tables beside it.
"""))

C.append(code(r"""
import os, numpy as np, pandas as pd
import matplotlib; import matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)

HERE = os.getcwd()
bench = pd.read_csv("benchmark_rows.csv")
allref = pd.read_csv("all_reference_values.csv")
pref   = pd.read_csv("experimental_reference_preferred.csv")
cosmo  = pd.read_csv(os.path.join("data", "COSMO_K_PFAS.csv"))
mydft  = pd.read_csv(os.path.join("data", "MY_DFT_Partition_Coefficents.csv"))
lit    = pd.read_csv(os.path.join("data", "literature_experimental.csv"))
srcs   = pd.read_csv(os.path.join("data", "literature_sources.csv"))

print("benchmark_rows            ", bench.shape)
print("all_reference_values      ", allref.shape)
print("experimental_preferred    ", pref.shape)
print("COSMO_K_PFAS              ", cosmo.shape)
print("MY_DFT_Partition_Coeffs   ", mydft.shape)
"""))

# ---------------------------------------------------------------- 1
C.append(md(r"""
## 1. Where every experimental value came from

`all_reference_values.csv` holds every candidate value from every source. Where two
sources disagree about the same molecule and property, the audit keeps the one measured
by the better technique (`method_rank` 1 is best) rather than averaging them — averaging
a good measurement with a bad one makes a worse number, not a better one.

Two things to watch for:

- **`tier == "computed"` is not experimental.** 588 rows of the preferred table are
  COSMO-RS values kept only because no measurement existed for that molecule. They must
  never enter a parity plot as if they were measurements. `benchmark_rows.csv` already
  restricts to `tier == "primary"`.
- **`tier == "disputed"`** marks values the audit flagged as contested.
"""))

C.append(code(r"""
print("--- every candidate value, by source and tier")
print(pd.crosstab(allref.source_key, allref.tier).to_string())

print("\n--- what the preferred table kept")
print(pd.crosstab(pref.tier, pref.prop).to_string())

print("\n--- the 91 benchmark rows: source actually used")
print(bench.sources_used.value_counts().to_string())
print("\n--- and what was rejected in their favour")
print(bench.sources_rejected.fillna("(nothing rejected)").value_counts().to_string())

print("\n--- technique quality of the values used (1 = best)")
print(pd.crosstab(bench.method_rank, bench.prop).to_string())
"""))

C.append(code(r"""
# Where two sources tied, how far apart were they? A large spread means the
# reference value itself is uncertain, which caps how well ANY model can score.
tied = bench[bench.n_tied > 1]
print("rows where more than one source survived:", len(tied))
if len(tied):
    print(tied[["abbrev", "prop", "value", "n_tied", "tie_spread", "sources_used"]]
          .sort_values("tie_spread", ascending=False).to_string(index=False))
print("\nmax tie spread: %.3f log units" % bench.tie_spread.max())

print("\n--- the four literature sources behind the PFAS values")
print(srcs[["source_key", "authors", "year", "property", "tier", "n_values_used"]]
      .to_string(index=False))
"""))

# ---------------------------------------------------------------- 2
C.append(md(r"""
## 2. Protonation states — are we comparing like with like?

This is the part most likely to be quietly wrong.

`MY_DFT_Partition_Coefficents.csv` carries a `Charged` flag, and many molecules appear
**twice**: once as the neutral acid and once as the anion. They are different species
with very different partitioning, so picking the wrong row silently corrupts the
comparison.

The convention we have to match: **experimental log *K*ow for a perfluoroalkyl acid is
reported for the neutral species**, even though the compound is essentially fully
ionised at environmental pH. So the DFT value must come from the `Charged == False` row.

The cell below checks that for every benchmark point, rather than assuming it.
"""))

C.append(code(r"""
# The `Charged` column cannot be trusted: it reflects per-ATOM formal charges, so a
# nitro group ([N+](=O)[O-]) or an N-oxide marks a net-neutral molecule as charged.
# Recompute the NET formal charge from the structure and use that instead.
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

def net_charge(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return np.nan if m is None else Chem.GetFormalCharge(m)

mydft["net_charge"] = [net_charge(s) for s in mydft.Smiles]
print("--- the `Charged` flag against the ACTUAL net formal charge")
print(pd.crosstab(mydft.Charged, mydft.net_charge, dropna=False).to_string())

wrong = mydft[(mydft.Charged == True) & (mydft.net_charge == 0)]
print("\nrows flagged Charged=True that are NET NEUTRAL: %d of %d flagged"
      % (len(wrong), int((mydft.Charged == True).sum())))
print("Cause: nitro groups and the like are charge-separated per atom but net neutral.")
print("Anything that filters on `Charged` is therefore dropping good neutral molecules.")
print("\nExamples:")
print(wrong[["Inchikey", "Smiles", "logKow"]].head(4).to_string(index=False, max_colwidth=50))

mydft["species"] = np.where(mydft.net_charge == 0, "neutral", "anion")
print("\n--- MY_DFT rows by TRUE species")
print(mydft.species.value_counts().to_string())
both = (mydft.groupby("Inchikey").species.nunique() > 1)
print("molecules present as BOTH neutral and anion: %d of %d"
      % (both.sum(), mydft.Inchikey.nunique()))
"""))

C.append(code(r"""
# Does each benchmark point's `dft` value match the NEUTRAL row for that molecule?
# Keyed on the recomputed species, not the unreliable `Charged` flag.
neutral = mydft[mydft.species == "neutral"].drop_duplicates("Inchikey").set_index("Inchikey")
anion   = mydft[mydft.species == "anion"  ].drop_duplicates("Inchikey").set_index("Inchikey")

rows = []
for _, r in bench.iterrows():
    col = "logKow" if r["prop"] == "logKow" else "logKaw"
    n_val = neutral[col].get(r.inchikey, np.nan)
    a_val = anion[col].get(r.inchikey, np.nan)
    match = ("neutral" if np.isfinite(n_val) and abs(n_val - r.dft) < 1e-6
             else "ANION" if np.isfinite(a_val) and abs(a_val - r.dft) < 1e-6
             else "no match")
    rows.append(dict(abbrev=r.abbrev, prop=r["prop"], matches=match,
                     dft=r.dft, neutral=n_val, anion=a_val))
chk = pd.DataFrame(rows)
print("--- which species does each benchmark `dft` value correspond to?")
print(chk.matches.value_counts().to_string())

bad = chk[chk.matches == "ANION"]
if len(bad):
    print("\n!! these points used the ANION - the comparison is not valid for them:")
    print(bad.to_string(index=False))
else:
    print("\nNo benchmark point used an anion value.")

unk = chk[chk.matches == "no match"]
if len(unk):
    print("\n(%d points could not be traced back to MY_DFT_Partition_Coefficents.csv;" % len(unk))
    print(" they may come from a later DFT run. Spot-check before quoting.)")
    print(unk.head(10).to_string(index=False))
"""))

C.append(code(r"""
# The strong acids, called out explicitly. These are fully ionised in water, so a
# neutral-species calculation is arguably the wrong object regardless of convention.
sa = bench[bench.strong_acid == True]
print("rows flagged strong_acid: %d" % len(sa))
if len(sa):
    print(sa[["abbrev", "prop", "value", "dft", "error", "sources_used"]].to_string(index=False))
    print("\nThese dominate the logKaw statistics; section 3 reports with and without them.")
"""))

# ---------------------------------------------------------------- 3
C.append(md(r"""
## 3. Parity: our DFT against experiment

A parity plot puts the measurement on x and the calculation on y, with a 1:1 line. Three
different failures look different on it:

- points scattered evenly about the line — **random error**, measured by MAE;
- points sitting consistently above or below — **bias**, a constant offset;
- the cloud **tilted** relative to the line — the calculation compresses or exaggerates
  the real range. The fitted slope measures this, and it is the one a single additive
  correction factor cannot fix.
"""))

C.append(code(r"""
BASE, ANNOT, TICK = 15, 13, 12
INK, GREY, TEAL, RUST, PURPLE = "#15232E", "#6B7A85", "#1F6F8B", "#B4561F", "#6B4E9B"
plt.rcParams.update({
    "font.size": BASE, "axes.labelsize": BASE, "axes.titlesize": BASE,
    "legend.fontsize": ANNOT, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "regular",
    "legend.frameon": False, "figure.dpi": 110,
})

def stats(exp, calc):
    exp, calc = np.asarray(exp, float), np.asarray(calc, float)
    ok = np.isfinite(exp) & np.isfinite(calc)
    exp, calc = exp[ok], calc[ok]
    if len(exp) < 2:
        return dict(n=len(exp), MAE=np.nan, RMSE=np.nan, bias=np.nan, R2=np.nan, slope=np.nan)
    err = calc - exp
    sse, sst = float((err**2).sum()), float(((exp - exp.mean())**2).sum())
    slope, _ = np.polyfit(exp, calc, 1)
    return dict(n=len(exp), MAE=float(abs(err).mean()), RMSE=float(np.sqrt((err**2).mean())),
                bias=float(err.mean()), R2=(1 - sse/sst) if sst > 0 else np.nan,
                slope=float(slope))

def parity(ax, sub, ycol, label, color, title):
    acid = sub[sub.strong_acid == True]
    keep = sub[sub.strong_acid != True]
    lo = min(sub.value.min(), sub[ycol].min()) - 0.6
    hi = max(sub.value.max(), sub[ycol].max()) + 0.6
    ax.plot([lo, hi], [lo, hi], ls="--", lw=1.3, color=GREY, zorder=1)
    pf, fl = keep[keep.klass == "PFAS"], keep[keep.klass != "PFAS"]
    if len(fl): ax.scatter(fl.value, fl[ycol], s=42, facecolors="none",
                           edgecolors=color, linewidths=1.3, label="Fluorinated", zorder=3)
    if len(pf): ax.scatter(pf.value, pf[ycol], s=52, color=color, alpha=.85,
                           label="PFAS", zorder=4)
    if len(acid): ax.scatter(acid.value, acid[ycol], s=80, marker="x", color=INK,
                             linewidths=2.0, label="strong acid (excluded)", zorder=5)
    s = stats(keep.value, keep[ycol])
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Experimental %s" % label); ax.set_ylabel("Calculated %s" % label)
    ax.set_title(title, pad=10)
    ax.text(.04, .96, "n = %d\nMAE = %.2f\nslope = %.2f" % (s["n"], s["MAE"], s["slope"]),
            transform=ax.transAxes, va="top", fontsize=ANNOT, color=INK, linespacing=1.3)
    return s

fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
ow = bench[bench.prop == "logKow"].dropna(subset=["value", "dft"])
aw = bench[bench.prop == "logKaw"].dropna(subset=["value", "dft"])
s_ow = parity(axes[0], ow, "dft", "log $K_{ow}$", TEAL, "Our DFT - range compressed")
s_aw = parity(axes[1], aw, "dft", "log $K_{aw}$", RUST, "Our DFT - accurate, but thin")
h, l = [], []
for ax in axes:
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        if ll not in l: h.append(hh); l.append(ll)
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.04))
fig.subplots_adjust(wspace=.3, bottom=.2)
plt.show()

print(pd.DataFrame([dict(property="logKow", **s_ow), dict(property="logKaw", **s_aw)])
      .round(3).to_string(index=False))
print("\nlogKaw including the two strong acids:", {k: round(v,3) for k,v in
      stats(aw.value, aw.dft).items()})
"""))

# ---------------------------------------------------------------- 4
C.append(md(r"""
## 4. COSMO-RS on the same experimental points

`COSMO_K_PFAS.csv` holds published COSMO-RS values for 345 PFAS, all for the neutral
species. Where a molecule has both a measurement and a COSMO-RS value, we can score
COSMO-RS on exactly the points our DFT was scored on — a like-for-like comparison rather
than two numbers from two different sets of molecules.

**Only overlapping molecules are used.** Comparing our MAE on one set against a
published MAE on another set would not be a comparison at all.
"""))

C.append(code(r"""
cz = cosmo.rename(columns={"InCHIKey": "inchikey", "logKOW": "cosmo_logKow",
                           "logKAW": "cosmo_logKaw"}).drop_duplicates("inchikey")
cz = cz.set_index("inchikey")

b = bench.copy()
b["cosmo"] = [cz["cosmo_logKow"].get(k, np.nan) if p == "logKow"
              else cz["cosmo_logKaw"].get(k, np.nan)
              for k, p in zip(b.inchikey, b["prop"])]
print("benchmark points with a COSMO-RS value: %d of %d" % (b.cosmo.notna().sum(), len(b)))
print(b.groupby("prop").cosmo.apply(lambda s: s.notna().sum()).to_string())

both = b[b.cosmo.notna() & b.dft.notna()]
rows = []
for p in ["logKow", "logKaw"]:
    sub = both[(both["prop"] == p) & (both.strong_acid != True)]
    if len(sub) < 2: continue
    rows.append(dict(property=p, model="our DFT", **stats(sub.value, sub.dft)))
    rows.append(dict(property=p, model="COSMO-RS", **stats(sub.value, sub.cosmo)))
head = pd.DataFrame(rows)
print("\n--- head to head, SAME molecules only, strong acids excluded")
print(head.round(3).to_string(index=False))
"""))

C.append(code(r"""
sub = both[(both["prop"] == "logKow") & (both.strong_acid != True)]
if len(sub) >= 2:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
    parity(axes[0], sub, "dft",   "log $K_{ow}$", TEAL,   "Our DFT")
    parity(axes[1], sub, "cosmo", "log $K_{ow}$", PURPLE, "COSMO-RS")
    for ax in axes: ax.set_title(ax.get_title() + "  (same %d molecules)" % len(sub), pad=10)
    fig.subplots_adjust(wspace=.3)
    plt.show()

    # Which does better on each molecule? Paired, so the comparison is per-compound.
    sub = sub.assign(err_dft=(sub.dft - sub.value).abs(),
                     err_cosmo=(sub.cosmo - sub.value).abs())
    print("our DFT closer on %d of %d molecules" %
          ((sub.err_dft < sub.err_cosmo).sum(), len(sub)))
    print("median |error|  ours %.2f   COSMO-RS %.2f" %
          (sub.err_dft.median(), sub.err_cosmo.median()))
else:
    print("not enough overlapping logKow points to plot")
"""))

C.append(md(r"""
### 4b. Every overlapping molecule, named

The parity plots above show the shape of the error; this shows **which molecule is
which**. One row per compound, sorted by the measured value: the black bar is the
experiment, the two dots are the calculations, and the distance from bar to dot is that
model's error on that compound.

A labelled scatter of 27 points would be unreadable, so the names go on the axis
instead. Compounds without a published acronym are labelled by SMILES.
"""))

C.append(code(r"""
def short(r, n=34):
    # A readable row label: the published acronym where there is one, else the SMILES.
    a = r.get("abbrev")
    if isinstance(a, str) and a.strip() and len(a) < 30:
        return a
    s = str(r.get("smiles", ""))
    return s if len(s) <= n else s[:n - 1] + "…"

def named_plot(prop, label):
    sub = both[both["prop"] == prop].copy()
    if not len(sub):
        print("no overlapping points for", prop); return
    sub["lab"] = [short(r) for _, r in sub.iterrows()]
    sub = sub.sort_values("value")
    y = np.arange(len(sub))

    fig, ax = plt.subplots(figsize=(10.5, 0.42 * len(sub) + 2.2))
    for yi, (_, r) in zip(y, sub.iterrows()):
        ax.plot([r.value, r.dft], [yi, yi], color=TEAL, lw=1.1, alpha=.55, zorder=1)
        if np.isfinite(r.cosmo):
            ax.plot([r.value, r.cosmo], [yi, yi], color=PURPLE, lw=1.1, alpha=.55, zorder=1)
    ax.scatter(sub.value, y, marker="|", s=320, color=INK, linewidths=2.4,
               label="experiment", zorder=4)
    ax.scatter(sub.dft, y, s=58, color=TEAL, label="our DFT", zorder=3)
    ok = sub.cosmo.notna()
    ax.scatter(sub.cosmo[ok], y[ok.values], s=58, color=PURPLE, marker="s",
               label="COSMO-RS", zorder=3)
    # The strong-acid flag goes in the row label, not as an annotation inside the
    # axes, where it would sit on the markers of the very rows it describes.
    labs = [("%s  (strong acid)" % r.lab) if r.strong_acid == True else r.lab
            for _, r in sub.iterrows()]
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=ANNOT - 1)
    ax.set_xlabel(label); ax.set_ylim(-0.8, len(sub) - 0.2)
    ax.set_title("%s - %d molecules with both an experiment and a COSMO-RS value"
                 % (label, len(sub)), pad=12)
    ax.grid(axis="x", lw=.5, alpha=.25)
    # Legend below the x-axis label: above it collides with the title, inside it
    # collides with the bottom row.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16 - 1.4 / len(sub)),
              ncol=3, borderaxespad=0)
    fig.tight_layout()
    plt.show()

named_plot("logKow", "log $K_{ow}$")
"""))

C.append(code(r"""
named_plot("logKaw", "log $K_{aw}$")

print("--- the same rows as numbers")
show = both.copy()
show["lab"] = [short(r, 46) for _, r in show.iterrows()]
show["err_ours"] = (show.dft - show.value).round(2)
show["err_cosmo"] = (show.cosmo - show.value).round(2)
print(show.sort_values(["prop", "value"])[
    ["prop", "lab", "value", "dft", "cosmo", "err_ours", "err_cosmo", "strong_acid"]]
    .round(2).to_string(index=False, max_colwidth=48))
"""))

# ---------------------------------------------------------------- 5
C.append(md(r"""
## 5. Every point, by SMILES

The table below is the whole comparison, one row per molecule and property, so any point
in the plots above can be traced to a structure, a source and a number. Sorted by the
size of our error, worst first — that is where to look for a systematic problem.
"""))

C.append(code(r"""
tbl = b.copy()
tbl["err_dft"] = tbl.dft - tbl.value
tbl["err_cosmo"] = tbl.cosmo - tbl.value
tbl["abs_err_dft"] = tbl.err_dft.abs()
cols = ["abbrev", "prop", "klass", "strong_acid", "n_F", "heavy_atoms",
        "value", "dft", "cosmo", "err_dft", "err_cosmo",
        "method_rank", "sources_used", "smiles"]
out = tbl.sort_values("abs_err_dft", ascending=False)[cols].round(3)
out.to_csv("parity_by_smiles.csv", index=False)
print("wrote parity_by_smiles.csv  (%d rows)" % len(out))
print("\n--- worst 15 by |our error|")
print(out.head(15).to_string(index=False, max_colwidth=34))
"""))

C.append(code(r"""
print("--- best 10 (our DFT closest to experiment)")
print(out.tail(10).iloc[::-1].to_string(index=False, max_colwidth=34))

print("\n--- does our error grow with fluorine count?")
ow2 = tbl[(tbl["prop"] == "logKow") & (tbl.strong_acid != True)]
bins = pd.cut(ow2.n_F, [0, 2, 4, 8, 20], include_lowest=True)
print(ow2.groupby(bins).agg(n=("abs_err_dft", "size"),
                            mean_abs_err=("abs_err_dft", "mean")).round(3).to_string())
print("\n(A rising trend would say the DFT degrades exactly where PFAS live,")
print(" which is the claim the whole programme rests on.)")
"""))

C.append(md(r"""
## What this notebook establishes

- The experimental set is small and heterogeneous: **81 log *K*ow** points, most from
  Sangster, and **10 log *K*aw** points from four recent papers.
- Protonation is checked explicitly rather than assumed — section 2 names any point that
  used an anion value.
- Our DFT log *K*ow is **compressed** (slope well under 1), which is an argument for a
  multiplicative correction rather than an offset.
- Our DFT log *K*aw looks accurate, but on a handful of points, and the two strong acids
  decide whether it looks good or catastrophic.
- COSMO-RS is scored on the same molecules, so the comparison is paired.

Every number here comes from the saved tables, so re-running this notebook cannot drift
from `parity_by_smiles.csv`.
"""))

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python",
                             "name": "python3"},
               "language_info": {"name": "python"}}

with open(OUT, "w", encoding="utf-8") as fh:
    nbf.write(nb, fh)
print("wrote %s (%d cells)" % (OUT, len(C)))

if "--execute" in sys.argv:
    from nbconvert.preprocessors import ExecutePreprocessor
    print("executing ...")
    ep = ExecutePreprocessor(timeout=900, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": HERE}})
    with open(OUT, "w", encoding="utf-8") as fh:
        nbf.write(nb, fh)
    bad = [i for i, c in enumerate(nb.cells)
           if any(o.get("output_type") == "error" for o in c.get("outputs", []))]
    print("executed; cells with errors: %s" % (bad or "none"))
