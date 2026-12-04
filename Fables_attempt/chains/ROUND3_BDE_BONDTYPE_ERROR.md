# The BDE model's error, by bond type — and what it does to every k(OH) claim

Run 2026-11-25 on Nate's machine. Script `Fables_attempt\audit3\30_bde_bondtype_error.py`.
Outputs `30_bde_holdout_scored.csv`, `30_bde_error_by_bondtype.csv`.

## Provenance of this analysis

Split reproduced from constants recovered out of `BDE_ML_clean.ipynb`:
`RANDOM_STATE = 42`, `HOLDOUT_FRAC = 0.15`, `GROUP_COL = 'Parent_SMILES'`,
`TARGET_COL = 'BDE_wB97X-V'`, `GroupShuffleSplit(n_splits=1, ...)`.
Featurisation recovered from `bde_predict_scalars.py`:
`X = [parent_FP(2048) | frag1_FP(2048) | frag2_FP(2048) | solvent_onehot(3)] = 6147`,
Morgan radius 2, 2048 bits.

**Two self-checks, both of which had to pass before any subgroup number was reported:**

| Check | Reproduced | Published | |
|---|---|---|---|
| holdout rows / parents | **1809 / 97** | 1809 / 97 | PASS |
| dev rows / parents | **10444 / 545** | 10444 / 545 | PASS |
| holdout MAE | **1.0646** | 1.0646 | PASS |
| holdout RMSE | **1.9506** | 1.9506 | PASS |
| holdout R² | **0.9840** | 0.9840 | PASS |

Exact to four decimal places on all three metrics. **The pipeline is reproduced, not
approximated**, so the breakdown below is a property of the published model rather than of
a re-implementation.

---

## 1. Error by bond type

| bond_type | n | MAE | median AE | p90 AE | max AE | bias | MAE / overall |
|---|---|---|---|---|---|---|---|
| C–F | 721 | 1.017 | 0.590 | 2.278 | 12.545 | −0.019 | 0.955 |
| C–C | 616 | 0.898 | 0.477 | 1.926 | 18.241 | +0.008 | 0.844 |
| C–O | 179 | 1.349 | 0.938 | 2.742 | 14.441 | +0.123 | 1.268 |
| **C–H** | **95** | **0.878** | 0.582 | 1.697 | 6.507 | +0.198 | **0.825** |
| H–O | 62 | 1.746 | 0.736 | **5.914** | 9.944 | −0.750 | 1.640 |
| C–S | 51 | 1.127 | 0.577 | 1.536 | 10.680 | +0.500 | 1.059 |
| O–P | 30 | 0.639 | 0.447 | 1.222 | 2.443 | +0.051 | 0.600 |
| O–S | 21 | 1.280 | 0.777 | 1.607 | 11.574 | +0.730 | 1.202 |
| C–N | 9 | 1.621 | 0.792 | 3.083 | 6.945 | +0.427 | 1.523 |
| N–S | 5 | 0.762 | 0.667 | 1.175 | 1.473 | −0.590 | 0.716 |
| C–P | 5 | 1.689 | 0.502 | 3.981 | 4.330 | +1.626 | 1.587 |
| **F–S** | **2** | **20.967** | 20.967 | 21.676 | 21.853 | **+20.967** | **19.694** |
| C–Cl | 1 | 0.838 | 0.838 | 0.838 | 0.838 | −0.838 | 0.788 |

### 1a. The C–H worry was wrong in direction

**C–H MAE is 0.878, which is 0.825× the pooled figure — the model is *better* on C–H than
on average, not worse.** The concern that motivated this analysis does not hold as posed.
C–F is 1.017 and C–C 0.898, so the three bond types that make up 93% of the table are all
near or below the pooled MAE, and the pooled number is dragged **up** by the small classes.

### 1b. F–S is broken, and it is a bias not a variance problem

**Both F–S bonds in the holdout are wrong by about 21 kcal/mol in the same direction** —
MAE 20.967 with bias +20.967, i.e. every error is positive and of the same magnitude. The
whole table has **6 F–S rows**; 2 fell in the holdout. This is not noise on a small class,
it is a systematic offset: the model has no usable F–S representation and **over-predicts
F–S bond strength by ~21 kcal/mol.** Any molecule whose weakest bond is F–S will be scored
as far more stable than it is. **Gate F–S out of the platform rather than reporting it with
a conformal interval**, since the 90% conformal quantile is 2.45 and the error here is 8.6×
that.

### 1c. H–O has the worst tail

MAE 1.746 with **p90 of 5.914** and bias −0.750 — a long, one-sided tail. The median AE is
0.736, so most H–O bonds are fine and a minority are badly wrong. That is the signature of
a mixed subgroup, not uniform difficulty.

### 1d. Three bond types are effectively unvalidated

The parent-level split allocated very unevenly, because grouping by parent means a bond
type concentrated in few parents can miss the holdout entirely:

| bond_type | rows in table | rows in holdout | holdout fraction |
|---|---|---|---|
| **H–N** | **42** | **0** | **0.000** |
| N–S | 103 | 5 | 0.049 |
| C–P | 68 | 5 | 0.074 |
| C–N | 115 | 9 | 0.078 |
| C–Cl | 58 | 1 | 0.017 |
| F–S | 6 | 2 | 0.333 |

**H–N has 42 rows in the table and zero in the holdout, so its error is not measured at
all.** C–Cl is measured on a single bond. The published holdout MAE is silent about five of
the fourteen bond types, and this is a property of parent-level grouping rather than a
mistake — but it means "holdout MAE 1.065" should not be quoted as covering the model's
whole scope.

---

## 2. Error by solvent

| Solvent | n | MAE | median AE | p90 AE | max AE | bias |
|---|---|---|---|---|---|---|
| Water | 1004 | 1.015 | 0.555 | 2.206 | **21.853** | +0.074 |
| DMSO | 417 | 1.111 | 0.654 | 2.491 | 10.982 | −0.072 |
| **Gas** | **388** | **1.143** | 0.591 | 2.379 | 20.080 | +0.117 |

Gas is the worst of the three. That matters because **atmospheric chemistry is gas-phase**,
and it compounds with the next section.

---

## 3. The number that actually changes: gas-phase C–H

Evans–Polanyi: **d(log k) = α · d(BDE) / (2.303 · R · T)**, with
2.303 · R · T = **1.3645 kcal/mol** at 298.15 K, and α taken as **0.3 to 0.5** for
H-abstraction.

| Basis | ΔBDE (kcal/mol) | d(log k), α 0.3–0.5 | n |
|---|---|---|---|
| pooled holdout MAE — **what the project has been quoting** | 1.065 | 0.234 – 0.390 | 1809 |
| C–H-specific MAE, all solvents | 0.878 | 0.193 – 0.322 | 95 |
| **gas-phase C–H MAE — the honest basis** | **1.360** | **0.299 – 0.498** | **24** |
| C–H 90th-percentile AE | 1.697 | 0.373 – 0.622 | 95 |
| C–F-specific MAE, for contrast | 1.017 | 0.224 – 0.373 | 721 |
| pooled 90% conformal quantile | 2.446 | 0.538 – 0.896 | — |

**Atmospheric k(OH) is a gas-phase H-abstraction quantity, so the defensible error basis is
the gas-phase C–H subset, and that MAE is 1.360 — 28% above the pooled figure and 55% above
the all-solvent C–H figure.** Every Evans–Polanyi uncertainty the project has quoted from
the pooled 1.065 is therefore **too small by roughly a third**: the honest range is
**0.30–0.50 log units, not 0.23–0.39.**

**And it rests on 24 bonds.** That is the real finding here — not that the model is bad at
C–H, but that the atmospheric claim is supported by two dozen held-out gas-phase C–H bonds
and should be reported with that n attached.

### The mechanism caveat, restated because it survives this analysis

This propagation applies **only to the H-abstraction channel — saturated HFCs and HFEs.**
Unsaturated HFOs and HCFOs sink by **OH addition to C=C**, where a BDE-based Evans–Polanyi
relation does not apply at all. Two mechanisms, one endpoint. **A single k(OH) model over
both would be fitting two different physics to one target.**

---

## 4. What to do with this

1. **Stop quoting 1.065 as the basis for atmospheric k(OH) uncertainty.** Use
   **1.360 (gas-phase C–H, n=24)** and state the n.
2. **Gate F–S out.** A +21 kcal/mol systematic offset on a 6-row class is not something a
   2.45 kcal/mol conformal interval can honestly cover.
3. **Report the per-bond-type MAE table alongside the headline**, because five of fourteen
   bond types are unmeasured or near-unmeasured in the holdout and H–N is entirely absent.
4. **The AtmVOCkin test is still the right next step and is now better specified.** Its
   **167 rows carry full Arrhenius A and B parameters**, and since Evans–Polanyi predicts an
   *activation energy* rather than a rate constant, those 167 are the correct test set —
   against a predicted-BDE error basis of 1.360, not 1.065.

## 5. One thing this analysis cannot tell you

The 24 gas-phase C–H holdout bonds come from however many distinct parents the grouping
allocated. **Records, compounds, references — the third number is not available here**,
because `BDE_Table.csv` carries no reference column: every value is DFT output at
wB97X-V, so there is no literature provenance to count. The table is internally consistent
computational data, which is the right thing for a surrogate target, but it means the model's
error is measured against its own level of theory and **not against experiment anywhere.**
That gap is not visible in any metric above.
