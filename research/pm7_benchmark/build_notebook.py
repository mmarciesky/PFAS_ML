"""Assemble PM7_Noise_Tolerance.ipynb and execute it with outputs saved."""
import os
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "PM7_Noise_Tolerance.ipynb")

C = []


def md(t):
    C.append(new_markdown_cell(t.strip("\n")))


def code(t):
    C.append(new_code_cell(t.strip("\n")))


# ----------------------------------------------------------------- opening
md(r"""
# Are semiempirical quantum properties good enough to use as model features?

**The question.** We want to feed quantum-chemical properties into the endpoint
models as inputs. Computing them with DFT is expensive. Computing them with a
semiempirical method such as PM7 is cheap. The claim under test is that the
cheap route will not work: that PM7-grade properties are too noisy to carry
information into a downstream model.

**The argument has two halves.**

1. *How much noise does PM7 actually have?* Measured here, directly, against
   the ωB97X-V reference, on molecules that were run at both levels.
2. *How much noise can a feature carry before it stops helping?* Measured here
   too, by taking the real DFT features, adding known amounts of random error,
   and watching the downstream model's advantage decay.

Put the two numbers side by side and the question answers itself. Neither half
is an opinion and neither is borrowed from the literature.

---

## What is measured, what is cited, and what is not done

Keeping these apart is the whole point, so they are kept apart everywhere below.

| | |
|---|---|
| **MEASURED** | PM7 and GFN2-xTB error against ωB97X-V, per property, on the molecules run at both levels in `Neutral_table_full.csv`. The noise-tolerance curves, from the endpoint data in the `rebuilds` tree. Everything with a number in it comes from one of these two. |
| **CITED** | A handful of published PM7 error figures from Stewart's PM7 paper, used only as a sanity check on the measurement. Each one was read out of the source; the ones that could not be found there are listed as unverified and are not used. |
| **NOT DONE** | The rest of the PM7 output lives on another server and was not available. Section 9 holds the code that will run the moment that file arrives. It computes nothing today and nothing here depends on it. |

A note on scope: the comparison below uses the molecules present at **both**
levels in the local table. That overlap is the analysis set, and it is the only
count quoted anywhere in this notebook.
""")

md(r"""
## 0. Setup

Everything is in plain scripts next to this notebook, so each step can be read,
re-run and argued with on its own:

| file | what it does |
|---|---|
| `pm7_data.py` | loads the quantum table, builds the paired comparisons, rebuilds BDEs |
| `semiempirical_error.py` | Part 1 and Part 2: the error statistics and the fluorination trend |
| `tolerance_lib.py` | Part 3 machinery: endpoint data, the baseline model, noise injection |
| `run_sweep.py` | runs the sweep (slow; writes `sweep_raw.csv`) |
| `thresholds.py` | turns the sweep into tolerance thresholds and the verdict table |
| `figures.py` | every PNG |
| `cited_values.py` | the published numbers, with the unverified ones quarantined |
| `pending_server_check.py` | section 9's placeholder |
""")

code(r"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)

import pm7_data as PD
import semiempirical_error as SE
import cited_values as CV
from IPython.display import Image, display

print("reference method :", PD.REFERENCE)
print("reference level  :", PD.REFERENCE_LEVEL)
print("test methods     :", PD.SEMIEMPIRICAL)
print("source table     :", PD.NEUTRAL)
""")

# ------------------------------------------------------------------ data
md(r"""
## 1. The data, and the join

`Neutral_table_full.csv` holds one row per (molecule, method). We want three of
the methods in it: the reference and the two semiempirical ones.

**The reference level of theory is ωB97X-V/def2-TZVPD with SMD solvation.**
Basis set and solvent model confirmed by Nate. Worth stating plainly, because
`ML\README.md` contradicts itself on TZVP versus TZVPD — TZVPD is the right
one, and every reference number below is at that level.

Two traps worth naming, because both would quietly produce wrong answers:

* **The ω.** The reference is `ωB97X-V`, with a real Greek omega. Read the file
  as UTF-8 and the name is correct; read it as cp1252 and the character turns
  into a `?`. More dangerous still, the table also contains `ωB97X-2`,
  `ωB97M-V` and `ωB97X-D3`, which are different methods that a loose match would
  sweep up. The code matches the exact string.
* **Radicals.** Most of these molecules are radicals, because the table exists
  to support bond-dissociation work. RDKit's ordinary SMILES parser repairs
  valences, which would merge a radical with its closed-shell namesake. The key
  used here parses without sanitisation and keeps the unpaired electrons.
""")

code(r"""
df = PD.load_neutral()
print(f"{len(df):,} rows, {df.Canonical_SMILES.nunique()} distinct structures, "
      f"{df.Method_Name.nunique()} methods")

rows = []
for m in [PD.REFERENCE] + PD.SEMIEMPIRICAL:
    s = df[df.Method_Name == m]
    rows.append(dict(method=m, rows=len(s), molecules=s.Canonical_SMILES.nunique(),
                     category=s.Method_Category.iloc[0] if len(s) else None))
print()
print(pd.DataFrame(rows).to_string(index=False))

# the look-alikes we must NOT pick up
print("\nsimilarly named methods in the file, deliberately excluded:")
print([n for n in df.Method_Name.dropna().unique()
       if "B97" in str(n) and str(n) != PD.REFERENCE][:8])
""")

code(r"""
# the analysis overlap: molecules carrying BOTH the reference and the method
ref_keys = set(df[df.Method_Name == PD.REFERENCE].key.dropna())
for m in PD.SEMIEMPIRICAL:
    k = set(df[df.Method_Name == m].key.dropna())
    print(f"{m:10s} overlap with {PD.REFERENCE}: {len(ref_keys & k)} molecules")
""")

md(r"""
### Which properties can honestly be compared

Not all of them, and the exclusions matter more than the inclusions.

**Excluded: total energies** (`Single Point`, `Enthalpy`, `Gibbs Free Energy`
taken as absolutes). PM7's "energy" is a semiempirical heat of formation;
ωB97X-V's is an all-electron total energy. They have different zeros and the
gap between them grows with the number of core electrons. Subtracting one from
the other measures a convention, not an error. These columns are used only to
build bond dissociation energies, which are energy *differences* and so are
method-comparable.

**Excluded: HOMO–LUMO.** About 65 paired molecules, in a column that is
sometimes a number and sometimes an `(alpha, beta)` pair. Too thin and too messy
to carry a claim.

**Excluded: adiabatic EA and IP.** No PM7 rows at all. Nothing to compare.

**Included:** dipole moment, vertical IP, vertical EA, zero-point energy, the
entropy term, and bond dissociation energy.

### Rebuilding the bond dissociation energies

BDE = H(fragment 1) + H(fragment 2) − H(parent), over the bond list in
`Enthalpy_Neutral_BDE_table.csv`. Both sides are rebuilt the same way from the
same columns, so any quirk of the reconstruction cancels in the comparison.

The check below rebuilds the *reference* BDE and compares it with the stored
`BDE_wB97X-V` column. That is a check on the join, not on the physics: it asks
whether the SMILES keys are finding the right rows.
""")

code(r"""
chk = PD.bde_reconstruction_check()
print(json.dumps(chk, indent=2))
msg = [
    "",
    "Reading: {} of {} bonds were rebuilt, so the keys find the right rows."
    .format(chk["n_reconstructed"], chk["n_bonds_total"]),
    "The rebuilt values sit {:.2f} kcal/mol from the stored column, with a"
    .format(chk["mean_offset_kcal"]),
    "scatter of {:.2f} kcal/mol.".format(chk["sd_kcal"]),
    "The offset is a convention and cancels, because both sides of the",
    "comparison are rebuilt the same way. The scatter does not cancel, so",
    "treat it as a floor: of the PM7 BDE noise reported below, up to about",
    "{:.1f} kcal/mol could be reconstruction artefact rather than PM7."
    .format(chk["sd_kcal"]),
]
print("\n".join(msg))
""")

# ------------------------------------------------------------------ part 1
md(r"""
## 2. Part 1 — how much noise does PM7 actually carry?

### Why "accuracy" is the wrong word here

A model does not care what a feature's zero is, or what units it is in. If PM7
reports every dipole 0.6 D too high, the model subtracts 0.6 and loses nothing.
If PM7 reports every dipole too high by a *variable* amount, nothing can undo
it, and the information the feature carried is gone.

So the headline number is not the mean error. It is the scatter left after the
best straight-line correction: fit

&nbsp;&nbsp;&nbsp;&nbsp;`reference ≈ a × semiempirical + b`

and take the standard deviation of what is left. That is what a downstream model
is stuck with. Call it the **irreducible scatter**. A property can have a
dreadful mean error and still be a fine feature if its scatter is tight; the
reverse is what kills it.

The regression runs that way round — reference *on* semiempirical — because the
semiempirical number is what the model would be handed, and the question is how
well it stands in for the DFT value.
""")

code(r"""
P1, P2, BINS, PAIR, _ = SE.run(verbose=False)
cols = ["prop", "method", "unit", "n", "ref_spread_iqr", "raw_me", "raw_mae",
        "raw_sd", "r2_raw", "slope", "resid_sd_affine", "r2_affine",
        "resid_sd_over_iqr"]
print("PART 1 -- measured on Nate's own table\n")
print(P1[cols].round(4).to_string(index=False))
""")

md(r"""
### Reading the table

* `raw_mae` is the ordinary accuracy figure. `resid_sd_affine` is the number
  that matters: the scatter a model cannot remove.
* `slope` says how much of the reference's variation the semiempirical value
  actually tracks. A slope well under 1 means the method compresses the range.
* `r2_affine` is the share of the reference's variance the semiempirical value
  explains *after* being given a free offset and scale. It is the fairest single
  summary of how much information the cheap number carries.
* `resid_sd_over_iqr` puts the scatter on the property's own scale, so the six
  properties can be compared with each other.

Two things in that table deserve to be said out loud.

**Dipole is the clearest failure, and its mean error hides it.** PM7's mean
unsigned dipole error on this set is around half a Debye, which sounds
tolerable. But the slope is about 0.69 and the affine R² is about 0.48: after
the best correction available, PM7 explains under half the variance of the DFT
dipole, and the leftover scatter is *larger* than the mean error. This is
exactly the case the section opened with — a respectable-looking MAE sitting on
top of a feature that has lost most of its information.

**BDE is the opposite shape, and still fails.** PM7's raw BDE error is large,
around 20 kcal/mol, but most of it is systematic: a big offset and a slope near
0.65. Correct for those and about 7 kcal/mol of scatter remains. The correction
helps a great deal and is still not enough, because 7 kcal/mol is a sizeable
fraction of the spread of the BDEs themselves.

**And two honest counter-examples.** Zero-point energy and the entropy term come
through at an affine R² above 0.99, with scatter under a tenth of their own
spread. PM7 is a perfectly good way to get those. The claim under test is not
"PM7 is bad at everything", and the notebook does not pretend otherwise.
""")

code(r"""
display(Image(os.path.join("figures", "fig1_pm7_vs_dft_parity.png")))
""")

md(r"""
**Figure 1.** PM7 against ωB97X-V for the two properties that matter most as
features. Dashed grey is the 1:1 line; red is the best affine fit. The dipole
panel shows a cloud, not a line. The BDE panel shows a genuine correlation
sitting a long way off 1:1 — the offset a model would absorb for free — with
real scatter about the fit. n is the number of paired molecules (bonds, for
BDE).
""")

md(r"""
### Does GFN2-xTB rescue it?

This is the question that decides how big the claim is. If PM7 alone fails, the
answer might be "use a better semiempirical method". If a second, quite
differently constructed semiempirical method fails in the same places, the
problem belongs to that level of theory rather than to PM7.
""")

code(r"""
display(Image(os.path.join("figures", "fig2_irreducible_noise.png")))
""")

md(r"""
**Figure 2.** Irreducible scatter, divided by each property's own spread, for
both semiempirical methods. Lower is better. The two methods agree closely about
*which* properties they can and cannot deliver: both are excellent for
zero-point energy and entropy, both lose most of the dipole, and both leave
large scatter on BDE — GFN2-xTB rather more than PM7. GFN2-xTB is not a way out.

That agreement is what upgrades the conclusion from a statement about PM7 to a
statement about semiempirical theory at this level.
""")

# ------------------------------------------------------------------ part 2
md(r"""
## 3. Part 2 — does the error get worse where PFAS live?

The expectation going in was that it would. Semiempirical methods are fitted
largely to general organic chemistry, so the natural guess is that they degrade
as fluorine content rises, and that a general-chemistry benchmark therefore
understates the problem for PFAS.

**That is not what the data show, and this section reports what the data show.**
""")

code(r"""
print(P2.round(4).to_string(index=False))
print()
print(BINS[BINS.method == "pm7"].round(3).to_string(index=False))
""")

code(r"""
display(Image(os.path.join("figures", "fig3_error_vs_fluorination.png")))
""")

md(r"""
**Figure 3.** PM7 residual against fluorine count, with the scatter inside each
fluorination bin drawn in red.

### The honest reading

For PM7 the trend is **absent for dipole and mildly *reversed* for BDE**. The
rank correlation between absolute residual and fluorine count is −0.29 for BDE
(permutation p ≈ 0.001), and the binned scatter falls from about 8.7 kcal/mol in
the least fluorinated quarter to about 4.6 kcal/mol in the most fluorinated. By
this measurement PM7's BDE error is *smaller* on the heavily fluorinated
molecules, not larger. GFN2-xTB leans the other way on BDE but not
significantly, so the two methods do not even agree on the direction.

Three things follow, and all three should be said at the meeting rather than
buried:

1. **The "it will be even worse for PFAS" argument is not supported by this
   dataset and should be dropped from the slide.** It was the expected result;
   it is not the measured one.
2. **A likely explanation, offered as interpretation and not as measurement.**
   The heavily fluorinated molecules here are largely perfluoroalkyl chains,
   which are structurally monotonous — the C–F bonds in a saturated chain
   resemble one another. The low-fluorine group is chemically far more varied.
   So the trend may be telling us about the diversity of the subsets rather than
   about fluorine. Testing that would mean matching on bond type, which has not
   been done.
3. **It does not rescue the feature.** Even in the most fluorinated bin the BDE
   scatter is around 4.6 kcal/mol, which section 5 shows is still past the
   tolerance threshold. The claim survives this negative result; the *reason*
   offered for it has to change.

There is one published counterpoint, and because it is published rather than
measured here it is kept in section 7 with the other citations: Stewart's own
PM7 paper reports that for compounds of H, C and F, PM7's heat-of-formation
error is *worse* than PM6's, and so are its bond lengths. That is a statement
about general fluorine chemistry from the method's own author. It does not
override the measurement above; the two are measuring different things on
different sets, and the notebook does not blend them.
""")

# ------------------------------------------------------------------ part 3
md(r"""
## 4. Part 3 — how much noise can a feature carry before it stops helping?

Now the other half. Take the real DFT features, add known amounts of random
error, and watch the downstream model's advantage decay.

### The setup, and why it is built this way

**The baseline and the model are not mine; they are the project's.** The sweep
uses configuration A1 from the endpoint notebooks — Morgan fingerprints at
radius 2 with 2,048 bits, plus eight RDKit descriptors — and a 300-tree random
forest, which is exactly the pairing whose ablation table established that these
DFT features help at all. On vapour pressure this reproduces the published
baseline RMSE of 1.066 to four decimal places, which is the check that the
pipeline is the same one.

This choice matters more than it looks. An earlier pass used a much richer
baseline (the full RDKit descriptor set plus MACCS keys, around 400 columns).
Against that baseline the DFT block added **nothing anywhere** — in several
places it hurt. That is a real and separately interesting finding, and it is
reported in section 6, but it makes the tolerance question unanswerable: a
feature worth nothing to begin with has no advantage to decay. So the sweep runs
on the baseline where the features demonstrably do help.

**The noise.** For each DFT column, Gaussian noise of width σ = k × (that
column's own robust spread), the spread being IQR/1.349 measured on the training
rows only. Noise is added to train and test alike, with independent draws,
because a semiempirical feature would be noisy everywhere. That follows the
convention already used by `probe_routes.py` in the rebuilds tree.

**The seeds.** Eight. Three (0, 1, 2) are development seeds and carried every
choice that had to be made — which endpoints, which subset, which groups. Five
(100–104) were held back and used for nothing until the final numbers. Both are
reported; the headline is the held-back set.

**Paired differences.** Control and noisy arm are fitted at the same seed and the
difference taken within the seed before averaging. These effects are a few per
cent and the run-to-run variation is the same size, so an unpaired comparison
would see nothing at all.
""")

code(r"""
import tolerance_lib as T
print("noise grid k        :", T.K_GRID)
print("development seeds   :", T.DEV_SEEDS)
print("held-back seeds     :", T.HOLDOUT_SEEDS)
print("\nfeature groups swept:")
for g, spec in T.GROUPS.items():
    print(f"  {g:9s} -> {spec['mapping']}")
""")

md(r"""
### The anchors: where do these features actually help?

Before measuring decay we have to establish there is something to decay. Two
anchors per endpoint on identical splits: a control with no DFT features, and a
clean arm with the real ones. The gap is everything the feature block is worth.
""")

code(r"""
A = pd.read_csv("anchors_raw.csv")
ctrl = A[A.group == "control"].set_index(["endpoint", "subset", "seed"])
rows = []
for (ep, g, sub), d in A[A.group != "control"].groupby(["endpoint", "group", "subset"]):
    if sub == "non-fluorinated":
        continue
    dd = []
    for _, r in d.iterrows():
        try:
            c = ctrl.loc[(ep, sub, r.seed)]
        except KeyError:
            continue
        if np.isfinite(r.mae) and np.isfinite(float(c.mae)):
            dd.append((float(c.mae) - r.mae, float(c.mae), int(c.n)))
    if not dd:
        continue
    a = np.array([x[0] for x in dd])
    rows.append(dict(endpoint=ep, group=g, subset=sub, n=dd[0][2],
                     control_mae=round(dd[0][1], 4),
                     gain_mae=a.mean(), gain_sd=a.std(ddof=1),
                     gain_pct=100 * a.mean() / dd[0][1]))
ANC = pd.DataFrame(rows)
print("positive gain = the DFT features REDUCE error (development seeds)\n")
for sub in ["all", "fluorinated", "run>=4 (PFAS)"]:
    s = ANC[ANC.subset == sub]
    if len(s):
        print(f"--- {sub} ---")
        print(s.drop(columns=["subset"]).round(4).to_string(index=False), "\n")
""")

md(r"""
### What the anchors decided, and what they ruled out

* **The gains live in the fluorinated cell, not the whole test set.** On the
  full test set the DFT block is flat or slightly harmful. That is sensible:
  these features come from surrogate models trained on fluorinated chemistry, so
  on a test set that is mostly ordinary organics they are out of domain. The
  tolerance measurement therefore runs on the fluorinated subset, and that is
  stated rather than quietly chosen.
* **Two endpoints carry a real, large advantage:** vapour pressure and boiling
  point, each around 15–20 % of MAE on the fluorinated cell, agreeing in
  direction and rough size with the repo's existing ablation table.
* **Melting point was dropped.** The DFT block makes it *worse* on every cell.
  There is no advantage to decay, so it cannot support this argument, and
  forcing it would be dishonest.
* **MDR1 efflux was dropped.** Only the combined block helps, by about 4 %, and
  it has no `run≥4` cell at all. Too small a lever for an hour of compute.
* **The `run≥4 (PFAS)` cells are not used for thresholds.** They hold between 4
  and 15 molecules. The percentages there look dramatic and mean very little.
* **Dipole alone could not be given a threshold.** On its own it does not help
  any endpoint here, so there is no advantage to halve. Its measured PM7 noise
  is still reported in Part 1; what is missing is the tolerance number to
  compare it against. That gap is stated in the verdict table rather than
  papered over.
""")

code(r"""
TH = pd.read_csv("pm7_tolerance_results.csv")
CU = pd.read_csv("tolerance_curves.csv")
hold = TH[TH.seed_set == "holdout"]
show = ["endpoint", "group", "subset", "n_test", "n_dft_cols",
        "clean_advantage_mae", "clean_advantage_se", "advantage_is_real",
        "k_half", "k_zero", "median_col_spread", "abs_half", "abs_zero"]
print("TOLERANCE THRESHOLDS -- held-back seeds only\n")
print(hold[show].round(4).to_string(index=False))
""")

md(r"""
`k_half` is the noise level at which the clean advantage has fallen by half and
`k_zero` where it reaches zero, both found by interpolating between the grid
points that bracket the crossing rather than snapping to the nearest one. A
threshold is only computed where the clean advantage is larger than twice its
own standard error; otherwise the row says so and no number is invented. `∞`
means the curve never crossed inside the swept range, which is a statement about
the range measured, not an extrapolation.

`abs_half` and `abs_zero` are the same thresholds in the property's own units —
k multiplied by the column's robust spread. For the BDE block, whose 73 columns
have different spreads, the median column spread is used and the full range is
in the CSV.
""")

code(r"""
display(Image(os.path.join("figures", "fig4_tolerance_curve.png")))
""")

md(r"""
**Figure 4.** The closing picture. Model error on the fluorinated test set
against the amount of random error added to each BDE feature, in kcal/mol. The
dashed grey line with its band is the control — the model with no DFT features
at all — so the gap between blue and grey is what the features are worth. The
blue band is the standard error over the held-back seeds. The vertical line
marks PM7's **measured** irreducible BDE scatter from Part 1.

Where that line sits relative to where the curve meets grey is the whole
argument in one picture.
""")

# ------------------------------------------------------------------ verdict
md(r"""
## 5. The verdict

Measured noise on one side, measured tolerance on the other, in the same
physical units.
""")

code(r"""
V = pd.read_csv("verdict_table.csv")
cols = ["endpoint", "group", "subset", "method", "measured_property",
        "measured_n", "measured_noise", "tol_half_abs", "tol_zero_abs",
        "noise_over_tol_half", "verdict"]
print(V[cols].round(3).to_string(index=False))
print("\nverdict rule: hopeless if measured noise >= 2x the half-advantage "
      "tolerance,\n              marginal between 0.8x and 2x, usable below 0.8x")
""")

md(r"""
### A caveat that has to travel with these numbers

The two sides are measured on different populations. PM7's scatter is measured
on the molecules run at both levels in the quantum table. The tolerance is
measured on the endpoint datasets, whose feature columns are *predicted* values
over thousands of mostly non-fluorinated molecules. Comparing them in absolute
physical units — Debye against Debye, kcal/mol against kcal/mol — is what makes
the comparison meaningful despite that, and it is why section 4 converts every
threshold out of k and into units. It is still a join across two populations,
and anyone pushing back on this analysis should push back there first.

A second caveat, smaller but real: the DFT feature columns in the endpoint
models are themselves surrogate-model predictions, not raw DFT. So the tolerance
measured is a downstream model's tolerance to error in the *feature values*,
whatever produced them. That is the right quantity for this question, but it is
not the same as tolerance to error in a directly computed DFT number.
""")

# ------------------------------------------------------------------ cited
md(r"""
## 6. A side finding worth a minute of the meeting

The feature block's value depends sharply on what it is competing against.

Against the A1 baseline used above — fingerprints plus eight descriptors — the
DFT block is worth 15–20 % of MAE on fluorinated molecules. Against a richer
baseline of the full RDKit descriptor set plus MACCS keys, roughly 400
interpretable columns, the same block was worth **nothing on any endpoint
tested**, and on boiling point it made things measurably worse.

That cuts both ways and should be presented as such. It is a warning about the
ablation table: some of the apparent value of the DFT features may be standing
in for descriptors that are cheap to compute and already available. It is also a
reason the tolerance result is conservative — it was measured in the regime
where the features look their best.
""")

md(r"""
## 7. The published numbers, as a cross-check only

These are **cited**, not measured. They are here to see whether the measurement
is in a sensible neighbourhood, and nothing in the conclusion rests on them.

Source: Stewart JJP, *Optimization of parameters for semiempirical methods VI*,
J Mol Model 2013;19(1):1–32, doi:10.1007/s00894-012-1667-x.
""")

code(r"""
print(CV.table().to_string(index=False))
print("\n\nNOT USED -- these could not be verified in the source:\n")
for k, v in CV.UNVERIFIED.items():
    print(f"* {k}\n    {v}\n")
""")

md(r"""
Two remarks.

The published dipole figure, 1.08 D average unsigned error on Stewart's general
validation set, is *larger* than the mean error measured here on Nate's
molecules. That is not a contradiction: different sets, and the measurement here
is of a different and more demanding quantity. It does say the measurement is
not wildly out of line with the method's reputation.

The second remark is the one worth repeating at the meeting: Stewart's own table
reports PM7 as **worse than PM6** for compounds of H, C and F, in both heats of
formation and bond lengths. The method's author documents fluorine as a weak
spot. That is a published statement about general fluorine chemistry and it sits
alongside — not on top of — the measured result in section 3, which found no
such trend inside this particular set.
""")

md(r"""
## 8. Your own numbers go here

A clearly marked, empty slot. Paste the PM7-versus-DFT figures from the
benchmarking paper into the dictionary below and the comparison re-runs against
them. Nothing is filled in, because nothing was available to fill in.
""")

code(r"""
# property -> (irreducible scatter, unit).  Leave empty to skip.
MY_OWN_NUMBERS = {
    # "dipole": (0.00, "D"),
    # "bde":    (0.00, "kcal/mol"),
}

if not MY_OWN_NUMBERS:
    print("empty -- nothing pasted in, so nothing computed here.")
else:
    hold = pd.read_csv("pm7_tolerance_results.csv")
    hold = hold[(hold.seed_set == "holdout") & hold.advantage_is_real]
    out = []
    for prop, (noise, unit) in MY_OWN_NUMBERS.items():
        g = {"dipole": "dipole", "bde": "bde"}.get(prop)
        for _, r in hold[hold.group == g].iterrows():
            ratio = noise / r.abs_half if r.abs_half and np.isfinite(r.abs_half) else np.nan
            out.append(dict(endpoint=r.endpoint, prop=prop, your_noise=noise,
                            unit=unit, tol_half=r.abs_half, ratio=ratio,
                            verdict="hopeless" if ratio >= 2 else
                                    "marginal" if ratio >= 0.8 else "usable"))
    print(pd.DataFrame(out).round(3).to_string(index=False))
""")

md(r"""
## 9. NOT DONE — the direct test against the rest of the PM7 output

The bulk of the PM7 output is on another server and was not available when this
notebook was executed. The cell below runs the moment a file appears at the
stated path and skips cleanly with a message when it does not. **It has not been
run against real data, and no number above depends on it.**

When the file arrives it will join on InChIKey, falling back to the
radical-aware canonical SMILES used throughout, recompute exactly the statistics
in Part 1, print them beside the local numbers, and say plainly if the wider set
shows a *tighter* scatter — which would weaken the claim.
""")

code(r"""
import pending_server_check as PSC
print("expected file:", PSC.SERVER_PM7, "\n")
_ = PSC.run()
""")

md(r"""
## 10. Summary

**The claim holds, and by a wide margin.**

On the fluorinated test sets, where these features demonstrably earn their keep,
the BDE block tolerates about **0.50 kcal/mol** of random error on boiling point
and about **3.50 kcal/mol** on vapour pressure before half its advantage is
gone. It is worthless — back to the no-feature baseline — at about
**2.8 and 6.4 kcal/mol** respectively.

PM7's measured irreducible BDE scatter against ωB97X-V/def2-TZVPD is
**7.29 kcal/mol**. That is 2.1 to 14.5 times the half-advantage tolerance, and
it is past the point where the advantage reaches zero on *both* endpoints. A
PM7-grade BDE feature would not be a weaker version of the DFT feature; it would
be worse than having no feature at all.

GFN2-xTB measures **12.37 kcal/mol** and is further out still, which is what
makes this a statement about semiempirical theory rather than about PM7.

The redox channel tells the same story: vapour pressure tolerates about
**0.13 V** of random error, and PM7's vertical-IP scatter is **0.95 eV**.

One sentence for the slide:

> Our endpoint models tolerate about 0.5–3.5 kcal/mol of random error in a bond
> dissociation feature before half its value is gone; PM7 carries 7.3 kcal/mol
> of irreducible scatter and GFN2-xTB 12.4, so semiempirical quantum properties
> cannot serve as transfer-learning features here.

And the shape of the argument, in order:

1. **Measured.** PM7's irreducible scatter, per property, after the best affine
   correction, on the molecules run at both levels locally.
2. **Measured.** GFN2-xTB fails in the same places, so this is about
   semiempirical theory rather than about PM7.
3. **Measured, and negative.** The error does not grow with fluorine content in
   this set — if anything it shrinks for BDE. The expected supporting argument
   did not survive contact with the data and has been dropped.
4. **Measured.** How much random error a feature can carry before its advantage
   halves, on the two endpoints where the features demonstrably help.
5. **Compared.** Where the measured noise sits against the measured tolerance.
6. **Not done.** The direct test on the full PM7 set, waiting on the server
   file; section 9 holds the code.
""")

nb = new_notebook(cells=C, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("wrote", OUT, f"({len(C)} cells)")
