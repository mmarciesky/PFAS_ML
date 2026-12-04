# Rebuilding OPERA's actual model, and putting the DFT features inside it

Previously the features were tested against a Morgan+RDKit random forest I built. That could show
whether they carry signal, but not whether they improve **the published model**. This does the
latter.

## The rebuild

OPERA's published method (Mansouri et al., *J Cheminform* 2018;10:10):
PaDEL 2.21 → 1,444 2D descriptors → prefilter → **genetic-algorithm selection** → **distance-weighted
kNN**, k optimised 3–7 by CV. The GA-selected subset is not published, so the selection is re-run.
That is a rebuild of the method they published.

| endpoint | published | rebuilt | |
|---|---|---|---|
| **Boiling point** | R² 0.93, RMSE 22.08 °C | **R² 0.926, RMSE 23.02** | within 4% |
| **Vapour pressure** | R² 0.92, RMSE 1.0 | **R² 0.901, RMSE 1.118** | within 12% |

Selected descriptors, boiling point: `nX, ATS1m, AATSC0s, nHmisc, nssssssS, SdssC, ETA_dEpsilon_D,
ETA_dPsi_A, ETA_Beta, ZMIC0, MLFER_L, VAdjMat` (k=7).
Vapour pressure: `ATS7m, ATS0p, ATSC2m, VC-4, ASP-0, VP-2, nHBint2, SssssC, nHBAcc,
nHBAcc_Lipinski, MLFER_E, TopoPSA` (k=6).

## Test 1 — append each DFT feature to the reproducing descriptor set

RMSE change against the rebuilt baseline, same kNN, same split:

| added | boiling point | vapour pressure |
|---|---|---|
| logKaw | **−2.2%** | **−3.6%** |
| logKow | −0.8% | +1.0% |
| gap (neutral) | +0.2% | −1.3% |
| gap (anionic) | +0.4% | −1.4% |
| oxidation | +1.0% | −0.2% |
| dipole | +1.0% | +0.5% |
| reduction | +2.0% | +0.2% |
| all 7 scalars | −2.1% | −0.6% |
| **BDE scalars (75)** | **+33.3%** | **+37.6%** |
| everything (82) | +32.0% | +34.5% |

**logKaw is the only consistent help, and it is small.** The BDE block is catastrophic here — but
that is a property of kNN, not of the features: kNN is distance-based, and 75 extra dimensions
destroys the distance metric. The same block *helped* in a random forest, which selects features
internally. Worth keeping both facts together.

## Test 2 — let the genetic algorithm choose freely

The stronger test, and one that cannot be gamed: pool PaDEL and the DFT features and let the GA
select 12 from all of them. If the DFT features carry information 1,444 PaDEL descriptors do not,
a blind selector will take them.

| endpoint | pool | DFT features chosen | result |
|---|---|---|---|
| Boiling point | 804 PaDEL + 82 DFT | **3 of 12** — `bde__CN_mean`, `bde__F_ratio`, `bde__CF_mean_x_pfrun` | RMSE 24.89, **worse** than the 23.02 pure-PaDEL baseline |
| Vapour pressure | 781 PaDEL + 82 DFT | **0 of 12** | RMSE 1.077, marginally better than 1.118 |

Vapour pressure's GA took **none** of the 82. Boiling point took three, and two of those
(`F_ratio`, `CF_mean_x_pfrun`) are largely fluorine-composition terms that PaDEL already carries as
`nX` and halogen counts — and the result was still worse than PaDEL alone.

## What this means

**Inside OPERA's own model, the DFT features add essentially nothing.** Given a free choice between
them and 1,444 PaDEL descriptors, the selection process mostly declines them. The one exception,
logKaw, buys 2–4%.

That is a different and better-grounded answer than the random-forest ablation gave, and the two
are not in conflict — they say the features carry *some* signal that a forest can exploit on small
fluorinated subsets, but little that PaDEL does not already encode for a distance-based model on
the full set.

**The honest reading:** PaDEL's 1,444 descriptors already capture most of what these seven
properties encode, at least for volatility. The features' value is not that they add information to
a large 2D descriptor set — it is that they are *interpretable physical quantities*, and that they
exist for compounds where measured values do not.

## Caveats

- Two endpoints only. Water solubility, melting point and fraction unbound are pending — PaDEL hung on a pathological structure in the water-solubility set and needs chunking with a per-molecule timeout.
- The GA is stochastic and was run with one seed, population 30, 20 generations. A longer run might select differently; the vapour-pressure result (0 of 12) is unlikely to flip, the boiling-point one (3 of 12) might.
- The rebuilt baselines are 4% and 12% off the published figures, so small effects measured against them carry that uncertainty.
