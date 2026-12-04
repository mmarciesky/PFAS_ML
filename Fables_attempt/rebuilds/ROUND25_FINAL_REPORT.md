# Do the DFT ML features help anywhere? — the whole arc, 15 endpoints

**Written overnight 2026-12-03 by Claude, on Nate's instruction.** Scope: the
full campaign from the first published-model reproduction through to the
round-25 GNN builds, plus an independent open-source model tier built for this
report. Companion documents are not repeated here: `REPORT.md` (the classical
rebuild and the 13-configuration DFT ablation), `OPERA_REBUILD.md` (OPERA's own
PaDEL/kNN model with the features inside it), `GNN_REPORT.md` (round-25
methodology), `ROUND25_PROGRESS_LOG.md` (the run-by-run record).

**Reading convention.** The objective is a replacement platform for fluorinated
chemistry, so the **fluorinated tier is the primary read** (n=48–151 per
endpoint). The `all` tier is context. The run≥4 PFAS cells are n=3–15 and are
reported but carry almost no inferential weight. Every percentage has its n
beside it. Differences below ~3% on the fluorinated tier are inside seed noise
and are not interpreted — that floor is measured, not assumed (the same
gnn/gnn+bde comparison on radiative efficiency came out −1.7% in one run and
+2.3% in another).

---

## The short answer

**Yes, in exactly two places, and the pattern that explains both is the same.**

1. **As input features to a weak molecular representation, on fluorinated
   volatility endpoints: large and real.** Against a Morgan+8-descriptor forest,
   the DFT block cuts fluorinated RMSE by 23% on boiling point (n=115) and 26%
   on vapour pressure (n=50).
2. **As a pretraining objective for the GNN, on the PK/ADME and solubility
   endpoints: large and real.** Pretraining the encoder on BDE buys 8–21% on the
   fluorinated tier across six endpoints at n=48–151.

**And the unifying finding: the DFT features substitute for representational
capacity rather than adding information.** The stronger the base representation,
the less they contribute — monotonically, across four independent model classes
that were never designed to be compared this way:

| base representation | BP fluorinated RMSE | what the DFT features add |
|---|---|---|
| Morgan + 8 descriptors, RF | 35.47 | **−23%** → 27.36 |
| PaDEL 1,444 descriptors, GA + kNN (OPERA's own method) | 23.02 | ~0; the GA declines 79 of 82 |
| best classical tier-C (HistGB/ExtraTrees, wide+dft) | 17.21 | marginal |
| **message-passing GNN on the molecular graph** | **13.07** | **nothing — slightly negative** |

The GNN with no DFT features whatsoever beats the DFT-boosted Morgan forest by
62% and OPERA's rebuilt published model by 43%, on the fluorinated tier. That is
the platform result. The features were doing real work, but the work they were
doing was standing in for a representation that now exists.

This is not a negative result about the DFT models. It relocates their value:
**as a pretraining signal and as interpretable physical quantities for compounds
with no measured values, not as columns appended at readout.**

---

## Stage 1 — Reproducing the published models

`results/REPRODUCTION.csv`. 14 of 15 endpoints; the published split where one
ships.

| endpoint | published | ours | verdict |
|---|---|---|---|
| boiling_point | RMSE 22.08 | 21.45 | reproduced |
| water_solubility | RMSE 0.86 | 0.815 | reproduced |
| vapour_pressure | RMSE 1.0 | 1.016 | reproduced |
| melting_point | RMSE 52.27 | 44.84 | **better by 14%** |
| acute_oral_ld50 | RMSE 0.47 | 0.582 | not reproduced |
| radiative_efficiency | RMSE 0.05 | 0.121 | not comparable — different data |
| thyroid_in_vitro | R² 0.81 | 0.386 | not comparable — n=16 test |
| 7 PK endpoints | none published | — | first baseline established |
| **atmospheric_oh_rate** | — | — | **NEVER RUN** |

The four OPERA physchem endpoints reproduce or beat their published figures
without PaDEL and without OPERA's genetic-algorithm descriptor selection. The
three that miss each have a stated reason rather than a mystery (CATMoS
retrained on Bishop 2024; Ding's 0.05 is 238 AR6 compounds under a seedless
split against our 142 Hodnebrog under leave-family-out; a 16-compound test set
cannot produce a comparable number).

**The one gap in "all endpoints".** `atmospheric_oh_rate` is endpoint 15 of 15
in `lib/endpoints.py` and has never been run — `datasets.load` raises
`NotImplementedError`, because it needs the Zenodo deposit
10.5281/zenodo.17141364 (CC BY 4.0, 1.8 MB) which is still unauthorised. It is
the only published model in the project that ships split, weights and
environment together, **and it is the endpoint where the BDE features have the
clearest mechanistic case** — OH-radical abstraction rate is directly a function
of C–H and C–F bond strength. Of everything in this report, authorising that
download is the single highest-value next action, because it is the one place
the BDE hypothesis would be tested on its home ground against a fully
reproducible published benchmark.

---

## Stage 2 — The DFT features added to a fingerprint baseline

`results/ABLATION_ALL.csv`. 13 configurations per endpoint — each of the 7
scalars alone, then natural groups, then the 75 BDE scalars, then all 82 —
against the same Morgan+8-descriptor forest on the same split.

**On general chemistry (`all` tier): nothing helps.** Median RMSE change across
14 endpoints is within ±1% for every feature and every group; best is logKaw at
−0.2%, helping 8 of 14. This is what the applicability domain predicts: 0–8%
in-domain coverage on drug-like compounds.

**On the fluorinated tier: flat medians, very non-flat distribution.** Medians
by feature set run −0.6% (partition) to +1.9% (EVERYTHING) — but the spread
runs from −26% to +16%, and the signal is concentrated in two endpoints.

| endpoint | n (fluor) | baseline | best config | RMSE | delta |
|---|---|---|---|---|---|
| vapour_pressure | 50 | 1.6838 | EVERYTHING (82) | 1.2425 | **−26.2%** |
| | | | all 7 scalars (no BDE) | 1.2475 | −25.9% |
| | | | oxidation ALONE | 1.3042 | −22.5% |
| | | | BDE scalars ONLY | 1.3219 | −21.5% |
| boiling_point | 115 | 35.4664 | EVERYTHING (82) | 27.3571 | **−22.9%** |
| | | | BDE scalars ONLY | 27.6420 | −22.1% |
| | | | logKaw ALONE | 31.9722 | −9.9% |

Both are volatility endpoints, and both are where in-domain coverage is highest
(27–29%). What carries the signal differs: on boiling point the BDE block alone
delivers essentially all of what all 82 achieve; on vapour pressure a single
column, oxidation potential, does most of the work of 82.

**Where they actively hurt**, fluorinated tier, n≥40: radiative_efficiency +16.0%
(all 7 scalars), +14.1% (redox), +12.8% (oxidation alone); acute_oral_ld50 +7.0%
and +5.2%; ppb_rat +5.9%; mdr1_efflux +5.3%. These are the 0–8%-coverage
endpoints — extrapolated feature columns adding variance and no signal.

**On the PFAS cells**, single features help on median (oxidation alone −6.0%,
6/7 endpoints) while all 82 together hurt (+4.8%, 3/7). Boiling point shows the
mechanism cleanly: on its 15 PFAS compounds logKaw alone gives −9.0% while the
75-column BDE block gives +10.6%. Seventy-five features against fifteen
compounds overfits; one feature does not. **Cell sizes bound all of this:**
boiling point 15, thyroid 14, radiative efficiency 12, melting point 5, vapour
pressure 4, LD50 3, fraction unbound 3.

---

## Stage 3 — The features inside OPERA's own published model

`OPERA_REBUILD.md`. PaDEL 2.21 → 1,444 descriptors → GA selection →
distance-weighted kNN, rebuilt to within 4% (BP, RMSE 23.02 vs published 22.08)
and 12% (VP, 1.118 vs 1.0).

Appending each DFT feature to the reproducing descriptor set: **logKaw is the
only consistent help, at −2.2% (BP) and −3.6% (VP).** The 75-column BDE block is
catastrophic here, +33% and +38% — but that is a property of kNN, not of the
features: 75 extra dimensions destroys a distance metric. The same block helped
in a random forest, which selects internally. Both facts belong together.

The stronger test: pool PaDEL and DFT features, let the GA select 12 freely.
**Vapour pressure took 0 of 82. Boiling point took 3 of 82** (`bde__CN_mean`,
`bde__F_ratio`, `bde__CF_mean_x_pfrun`) — and still scored worse than PaDEL
alone (24.89 vs 23.02), with two of the three being fluorine-composition terms
PaDEL already carries as `nX` and halogen counts.

Given a blind choice between the 82 DFT features and 1,444 PaDEL descriptors, a
selector mostly declines them. PaDEL already encodes most of what these seven
properties capture, at least for volatility.

---

## Stage 4 — The round-25 GNN campaign

`GNN_REPORT.md` for method; `ROUND25_PROGRESS_LOG.md` for the run record. The
campaign asks whether per-bond BDE helps as a *graph edge feature*, with four
probe routes, plus a 14-arm matrix and transfer learning.

**Scope, which is narrower than it looks.** The probe routes are deliberately
restricted to the endpoints with a scoreable PFAS cell
(`PFAS_EPS`, 7 endpoints): node-level BDE 7, per-feature ablation 7, noise 6
(water solubility excluded, 0 PFAS in test), learning curves 2 (BP, MP). Only
per-bond edge BDE spans all 14, via the arm matrix and transfer arms.

### 4a. Is the BDE model's accuracy the limiting factor? No — 6/6 endpoints

BDE edge values corrupted with gaussian noise at 0/1/2/5/10 kcal/mol. The BDE
model's own error is ~1 kcal/mol, so noise=10 is ten times its real error.

| tier | n | 0 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|---|
| BP all | 1358 | 14.06 | 13.61 | 13.75 | 13.82 | 13.88 |
| BP fluorinated | 115 | 14.44 | 13.85 | 12.96 | 14.03 | 13.49 |
| MP all | 2150 | 40.62 | 40.29 | 39.92 | 41.15 | 40.35 |
| MP fluorinated | 149 | 40.08 | 38.35 | 37.24 | 39.66 | 38.75 |
| VP all | 679 | 1.1501 | 1.1141 | 1.1068 | 1.0869 | 1.0901 |
| VP fluorinated | 50 | 1.2168 | 1.1908 | 1.2528 | 1.1627 | 1.1796 |
| FU all | 807 | 0.4770 | 0.4701 | 0.4808 | 0.4775 | 0.4752 |
| FU fluorinated | 151 | 0.4739 | 0.4640 | 0.4795 | 0.4910 | 0.4717 |
| Thyroid all | 10 | 34.999 | 33.910 | 34.230 | 32.602 | 34.429 |
| RE all | 121 | 0.06618 | 0.06752 | 0.06980 | 0.07032 | 0.06865 |
| RE fluorinated | 52 | 0.09719 | 0.09899 | 0.10316 | 0.10366 | 0.10043 |

Flat on all six, on both the all and fluorinated tiers, at ten times the BDE
model's real error. On vapour pressure RMSE slightly *improves* with noise,
which is the signature of a feature contributing variance and nothing else.

**So more BDE training data would not change the downstream result**, and the
BDE model's accuracy is not what is limiting anything. Radiative efficiency is
the only endpoint with a hint of a dose-response (+2.0/+5.5/+6.3/+3.7%) and it
is non-monotonic on n=121 under leave-family-out — at most faint, and not
corroborated by the arm matrix, where the same comparison runs the other way.

### 4b. Does a per-atom BDE encoding help where per-bond did not? No — 7/7

RMSE, `all` tier. gnn / gnn+bde / gnn+bdenode / gnn+bde+bdenode:

| endpoint | n | gnn | +bde | +bdenode | +bde+bdenode |
|---|---|---|---|---|---|
| boiling_point | 1358 | **13.479** | 13.914 | 14.270 | 14.086 |
| melting_point | 2150 | **39.836** | 39.925 | 40.470 | 40.703 |
| vapour_pressure | 679 | 1.1020 | 1.1287 | 1.1126 | **1.0990** |
| fraction_unbound | 807 | 0.4732 | **0.4698** | 0.4829 | 0.4844 |
| water_solubility | 1059 | 0.7047 | **0.7025** | 0.7256 | 0.7302 |
| radiative_efficiency | 121 | 0.0673 | **0.0662** | 0.0907 | 0.1015 |
| thyroid_in_vitro | 10 | **32.55** | 33.59 | 37.45 | 36.85 |

`bdenode` is worse than plain `gnn` on 7/7 on the all tier and 6/6 on the
fluorinated tier where it differs — worst on radiative efficiency (+35% for
bdenode, +51% for bde+bdenode). Stacking bdenode on per-bond bde does not
rescue it. Extra input dimensions carrying no usable signal.

### 4c. Do the features substitute for endpoint data? Neither — there is no advantage to trade

Learning curves, RMSE all tier, gnn vs gnn+bde:

| endpoint | 0.10 | 0.25 | 0.50 | 1.00 |
|---|---|---|---|---|
| BP (n=1358) | 22.976 / 23.475 | 20.005 / 19.500 | 16.051 / 16.609 | 13.721 / 13.665 |
| MP (n=2150) | 53.080 / 54.649 | 46.784 / 46.278 | 42.200 / 42.699 | 40.363 / 39.683 |

The gap alternates sign and stays inside ±3.5%, with no trend against
train_frac. Both arms gain equally from data. The question as posed does not
apply, because there is no advantage at any train fraction to shrink or persist.
It reproduces on MP, where plain gnn is far weaker (r² 0.84 vs BP's 0.97), so it
is not an artefact of BP being easy.

Secondary: MP gains only 24% RMSE over a 10× data increase (648 → 6480) against
BP's 40%. MP is approaching a ceiling that is most likely label noise, not model
capacity — more melting-point data is a poor investment.

### 4d. Edge BDE as an input feature, all 14 endpoints, fluorinated tier

`results/GNN_ALL.csv`. Plain `gnn` vs `gnn+bde`:

| endpoint | n | gnn | gnn+bde | delta |
|---|---|---|---|---|
| acute_oral_ld50 | 140 | 0.6620 | 0.6593 | −0.4% |
| boiling_point | 115 | 13.071 | 13.130 | +0.5% |
| fraction_unbound | 151 | 0.4781 | 0.4796 | +0.3% |
| hlm_clearance | 113 | 0.4778 | 0.4719 | −1.3% |
| mdr1_efflux | 97 | 0.4859 | 0.4871 | +0.2% |
| melting_point | 150 | 37.843 | 39.980 | +5.6% |
| ppb_human | 112 | 0.4118 | 0.3883 | −5.7% |
| ppb_rat | 48 | 0.4977 | 0.5048 | +1.4% |
| radiative_efficiency | 52 | 0.0974 | 0.0997 | +2.3% |
| rlm_clearance | 113 | 0.4486 | 0.4245 | −5.4% |
| solubility_ph68 | 68 | 0.7128 | 0.7006 | −1.7% |
| thyroid_in_vitro | 10 | 32.548 | 34.479 | +5.9% |
| vapour_pressure | 50 | 1.2288 | 1.2140 | −1.2% |
| water_solubility | 53 | 0.8804 | 0.8391 | −4.7% |

Seven better, seven worse, median ≈ 0. **As an input feature to a GNN, BDE does
nothing for fluorinated chemistry** — and this is the tier that matters, at
n=48–151, not the n=3–15 PFAS cells.

Three independent probe routes agree with that, by three different mechanisms:
noise-invariance says the model is not reading the values; the node encoding
says a richer encoding of the same values does not help; the learning curves say
there is no advantage at any data scale. All three tested BDE *as a feature*,
and all three were right to find nothing.

### 4e. The transfer arms — where the fluorinated gains actually are

This is the block that had never been summarised. Best arm per endpoint against
plain `gnn`, fluorinated tier. `pre(X)` = encoder initialised from a checkpoint
pretrained on X; `,frozen` = encoder held fixed.

| endpoint | n | gnn | best arm | RMSE | delta |
|---|---|---|---|---|---|
| solubility_ph68 | 68 | 0.7128 | gnn+pre(patents) | 0.5601 | **−21.4%** |
| | | | gnn+pre(bde) | 0.5641 | −20.9% |
| ppb_rat | 48 | 0.4977 | gnn+bde+pre(bde) | 0.4287 | **−13.9%** |
| | | | gnn+pre(bde) | 0.4462 | −10.3% |
| water_solubility | 53 | 0.8804 | gnn+bde+pre(patents_bde) | 0.7889 | **−10.4%** |
| acute_oral_ld50 | 140 | 0.6620 | gnn+pre(bde) | 0.5970 | **−9.8%** |
| | | | gnn+pre(patents_bde) | 0.6044 | −8.7% |
| mdr1_efflux | 97 | 0.4859 | gnn+bde+pre(patents) | 0.4429 | **−8.8%** |
| fraction_unbound | 151 | 0.4781 | gnn+bde+pre(bde) | 0.4406 | **−7.8%** |
| hlm_clearance | 113 | 0.4778 | gnn+pre(patents) | 0.4448 | −6.9% |
| ppb_human | 112 | 0.4118 | gnn+bde | 0.3883 | −5.7% |
| rlm_clearance | 113 | 0.4486 | gnn+bde | 0.4245 | −5.4% |
| vapour_pressure | 50 | 1.2288 | gnn+dft | 1.1760 | −4.3% |
| thyroid_in_vitro | 10 | 32.548 | gnn+pre(patents) | 29.574 | −9.1% (n=10) |
| boiling_point | 115 | **13.071** | plain gnn wins | — | — |
| melting_point | 150 | **37.843** | plain gnn wins | — | — |
| radiative_efficiency | 52 | **0.0974** | plain gnn wins | — | — |

**The headline for the DFT programme: BDE works as a pretraining objective.**
`pre(bde)` and `pre(patents_bde)` are among the best arms on acute_oral_ld50
(−9.8%), ppb_rat (−13.9%/−10.3%), solubility_ph68 (−20.9%), fraction_unbound
(−7.8%) and water_solubility (−10.4%). This is the *same BDE information* that
does nothing as an input feature. Pretraining on BDE shapes how the encoder
represents bonding; handing BDE in as a number asks the model to use a value it
can already infer from the graph it was given.

**Two qualifications that are design constraints, not caveats.**

- *Transfer is not blanket-applicable.* It helps the PK/ADME and solubility
  endpoints by 7–21% and **hurts** the three physical endpoints with tight or
  family-held-out splits: on BP the transfer arms run 15.8–25.1 against plain
  gnn's 13.07; on RE 0.105–0.184 against 0.0974. Those three endpoints should be
  trained from scratch.
- *`,frozen` is consistently wrong.* Nearly every frozen variant is worse than
  its unfrozen twin, often badly (BP 23.3–25.1; fraction_unbound 0.548 vs 0.441;
  rlm 0.634 vs 0.499). The gain requires fine-tuning the encoder, not reusing it.

### 4f. Per-feature ablation — each DFT scalar alone at GNN readout

The last route to finish, and the most direct test of "do the DFT features help
anywhere" inside the GNN. All 7 endpoints complete. Percentage change vs plain
`gnn`; **positive means worse**.

**Fluorinated tier — the primary read**

| endpoint | n | gnn | logKow | logKaw | dipole | gap_neu | gap_ani | oxid | reduction |
|---|---|---|---|---|---|---|---|---|---|
| boiling_point | 115 | 12.741 | +9.4 | +10.9 | +14.1 | +7.7 | +17.0 | +11.7 | +8.5 |
| melting_point | 149 | 37.660 | +8.6 | −1.5 | +5.1 | +7.7 | +6.6 | +6.7 | +4.8 |
| vapour_pressure | 50 | 1.1940 | −0.3 | +7.0 | +2.3 | 0.0 | +7.7 | −0.2 | +0.7 |
| fraction_unbound | 151 | 0.4762 | −0.4 | −0.1 | +1.4 | +2.5 | −1.4 | +1.8 | −2.3 |
| water_solubility | 53 | 0.8372 | +0.1 | +2.5 | +1.4 | −0.4 | +1.2 | −1.7 | **−4.0** |
| radiative_efficiency | 52 | 0.0994 | +8.6 | +5.7 | +6.5 | +3.9 | +5.4 | +12.4 | +3.4 |
| thyroid_in_vitro | 10 | 32.607 | +16.2 | +3.1 | +2.7 | +0.3 | −0.2 | +1.7 | +11.6 |

Median across endpoints, fluorinated: oxidation +1.8, gap_neutral +2.5, dipole
+2.7, logKaw +3.1, reduction +3.4, gap_anionic +5.4, logKow +8.6. Every median
is positive.

**All tier**

| endpoint | n | gnn | logKow | logKaw | dipole | gap_neu | gap_ani | oxid | reduction |
|---|---|---|---|---|---|---|---|---|---|
| boiling_point | 1358 | 13.710 | +2.8 | +3.8 | +2.0 | +3.2 | +0.8 | +2.1 | +1.7 |
| melting_point | 2150 | 39.839 | +1.0 | −0.1 | +1.7 | +1.2 | +2.0 | +1.9 | +0.7 |
| **vapour_pressure** | 679 | 1.1451 | **−4.9** | −2.0 | **−3.7** | −2.3 | +0.5 | −1.2 | **−5.2** |
| fraction_unbound | 807 | 0.4741 | +2.0 | +1.8 | +1.7 | +1.7 | +1.5 | +1.4 | −0.0 |
| water_solubility | 1059 | 0.6944 | +0.4 | +2.8 | +2.9 | +1.6 | +0.1 | +0.3 | +2.7 |
| radiative_efficiency | 121 | 0.0677 | +8.5 | +6.8 | +7.8 | +3.0 | +4.6 | +11.7 | +6.7 |
| thyroid_in_vitro | 10 | 32.607 | +16.2 | +3.1 | +2.7 | +0.3 | −0.2 | +1.7 | +11.6 |

**The strongest way to state this result.** Allow post-hoc selection of the
single best of seven features per endpoint — a deliberately generous test that
should beat the baseline by chance alone. On the fluorinated tier the best
feature beats plain `gnn` on 5 of 7 endpoints, with a **median gain of −0.3%**.
On the all tier, 3 of 7, median **+0.0%**. Given seven attempts and the freedom
to pick the winner afterwards, the DFT scalars buy essentially nothing inside
the GNN.

**Two genuine exceptions, both small and both worth naming.**

1. **Vapour pressure, all tier (n=679).** Four of seven features individually
   beat plain gnn — reduction −5.2%, logKow −4.9%, dipole −3.7%, gap_neutral
   −2.3% — above the ~3% noise floor. Its fluorinated tier is flat, so this is a
   general-chemistry gain, not a fluorinated one. It matters because vapour
   pressure was *also* the biggest DFT win in the classical ablation (−26%
   fluorinated) and is the endpoint where my own open-source model beats the GNN
   (stage 6). Volatility is where these features have residual value.
2. **Reduction potential is the only feature that is ever repeatedly useful** —
   VP all −5.2%, water solubility fluorinated −4.0%, fraction unbound
   fluorinated −2.3%, and it is the least harmful feature on boiling point. If
   any single column survives into the platform, it is this one.

**Radiative efficiency is now clearly negative**, which retracts the tentative
lead flagged at 01:46: every feature hurts it, oxidation worst at +11.7% (all)
and +12.4% (fluorinated). Earlier apparent support for RE came from a
within-noise difference in a single arm.

PFAS cells remain uninterpretable and are recorded for completeness only:
fraction_unbound n=3 shows logKaw at −47.5%, melting_point n=5 swings from
oxidation −25.9% to gap_anionic +57.2% on the same five compounds.

---

## Stage 5 — Campaign completion status

**All 22 campaign jobs finished, 22/22 ok. Nothing failed at any point in the
round-25 campaign**, across the arm matrix, transfer arms, chain, and all four
probe routes. `chain: 3/3 ok`. Route coverage as delivered:

| route | endpoints | status |
|---|---|---|
| arm matrix (14 arms) | 14 | complete |
| transfer arms | 14 (84 files) | complete |
| noise sensitivity | 6 | complete |
| node-level BDE | 7 | complete |
| learning curves | 2 (BP, MP) | complete |
| per-feature ablation | 7 | complete |
| **atmospheric_oh_rate (any route)** | **0** | **never run — data unauthorised** |

The one operational note for the record: a stale `VRAM_LIMIT_MB` in
`gpu_watchdog.ps1` sat below idle ComfyUI's ~4.9 GB footprint and suspended
training for ComfyUI merely being open, costing about nine hours on 2026-12-02.
Raised to 6500 and the queue then ran 2/22 → 22/22. A second, separate issue
remains open: the watchdog's `UTIL_LIMIT = 55` is tripped by the training job's
*own* GPU utilisation (~57%, falling to 2% the instant it suspends), so it
suspended and resumed every 15–30 seconds through the night and cost roughly
half the remaining wall clock. It needs to measure other processes' utilisation
only, or be dropped now that the VRAM check works. Unedited — not authorised.

---

## Stage 6 — An independent open-source model tier

Built overnight for this report (`claude_overnight/best_models.py`), to answer a
question the campaign could not answer on its own: *is the GNN good, or is the
comparison baseline weak?* Every earlier tier shares lineage with Nate's
pipeline. This one does not.

**Design.** RDKit descriptors (~210) + 14 fluorine-aware engineered features
(nF, F/heavy, F/C, nCF3, nCF2, nCF, nSO3H, nCOOH, ether count, longest
perfluoro run and run≥4 / run≥6 flags, unaccounted F) + MACCS 167 + Morgan r2
2048 + Morgan r3 1024, cleaned to 1,838–3,455 columns. Six learners — RidgeCV,
RandomForest, ExtraTrees, HistGradientBoosting, XGBoost, SVR (n≤3000) — blended
by non-negative least squares on out-of-fold predictions, with **grouped** folds
where the test split is leave-family-out. **None of the DFT features are used.**
CPU only; the GPU was left to the campaign throughout. Splits replicate
`gnn_run.py` exactly and scoring uses `lib.evaluate.three_tier`, so every number
below is directly comparable to the GNN numbers.

**Fluorinated tier — the primary read.** Negative percentage = the GNN beats me.

| endpoint | n | my best | arm | GNN best | GNN arm | classical C | GNN vs mine |
|---|---|---|---|---|---|---|---|
| radiative_efficiency | 52 | 0.1378 | hgb | 0.0966 | gnn+bdescalars | 0.1661 | **−29.9%** |
| boiling_point | 115 | 17.382 | et | 13.071 | gnn | 17.214 | **−24.8%** |
| rlm_clearance | 113 | 0.5259 | xgb | 0.4245 | gnn+bde | 0.5239 | −19.3% |
| solubility_ph68 | 68 | 0.6576 | svr | 0.5601 | gnn+pre(patents) | 0.6677 | −14.8% |
| hlm_clearance | 113 | 0.4955 | blend | 0.4448 | gnn+pre(patents) | 0.5185 | −10.2% |
| water_solubility | 53 | 0.8750 | xgb | 0.7889 | gnn+bde+pre(patents_bde) | 0.9261 | −9.8% |
| ppb_human | 113 | 0.4188 | blend | 0.3883 | gnn+bde | 0.4059 | −7.3% |
| acute_oral_ld50 | 144 | 0.6364 | blend | 0.5970 | gnn+pre(bde) | 0.6628 | −6.2% |
| melting_point | 150 | 40.266 | xgb | 37.843 | gnn | 40.663 | −6.0% |
| fraction_unbound | 151 | 0.4688 | xgb | 0.4406 | gnn+bde+pre(bde) | 0.4725 | −6.0% |
| mdr1_efflux | 97 | 0.4682 | blend | 0.4429 | gnn+bde+pre(patents) | 0.4732 | −5.4% |
| ppb_rat | 49 | 0.4197 | blend | 0.4287 | gnn+bde+pre(bde) | 0.4653 | +2.1% |
| **vapour_pressure** | 50 | **1.0526** | xgb | 1.1760 | gnn+dft | 1.0743 | **+11.7%** |

**The GNN's best arm wins 11 of 13 on the fluorinated tier, median −7.3%.** But
*plain* `gnn` wins only 6 of 13 (median +0.6%) — so roughly half the GNN's
advantage over a strong independent classical baseline comes from the transfer
arms, not from the architecture alone. That is a material finding for how the
platform should be built.

**My tier is level with or better than Nate's best classical tier-C on 11 of 13
endpoints**, which is the check that matters for interpreting stage 6: the
baseline the GNN is beating is a real one, independently constructed, not a
strawman.

### Where my tier wins, and what that tells you

- **Vapour pressure, decisively.** Fluorinated 1.0526 vs the GNN's 1.1760
  (+11.7%); all tier 0.9123 vs 1.0261 (+12.5%). Combined with perfeat (stage 4f:
  four DFT features individually improve VP) and the classical ablation (−26%
  fluorinated), vapour pressure is consistently the endpoint that behaves
  differently from every other. The GNN is the wrong architecture there.
- **Acute oral LD50, all tier.** Mine 0.5383 against the GNN's best 0.5474 and
  classical-C's 0.5693 — the best of the three, and 7.5% better than the
  pipeline's earlier 0.582. Still short of CATMoS's published 0.47, which
  `REPORT.md` correctly treats as a moved reference point rather than a target.
- **ppb_rat** is a tie within the noise floor (+2.1%, n=49).

### Against the published figures, on the shipped splits

This is the one published comparison that is legitimately like-for-like, because
these are the published splits.

| endpoint | published | Nate's repro | my tier | GNN best |
|---|---|---|---|---|
| boiling_point | 22.08 | 21.45 | 16.011 | **13.455** |
| melting_point | 52.27 | 44.84 | 41.842 | **41.231** |
| water_solubility | 0.86 | 0.815 | 0.7254 | **0.6970** |
| **vapour_pressure** | 1.0 | 1.016 | **0.9123** | 1.0261 |

**My open-source tier beats the published OPERA figure on all four physchem
endpoints** (by 27%, 20%, 16% and 9%), and the GNN beats it on three of four.
Neither uses PaDEL or OPERA's genetic-algorithm selection.

### Honest notes on my own tier

- **A bug I introduced and fixed.** RidgeCV extrapolates wildly on a few test
  molecules in these wide sparse matrices. Its out-of-fold score looked healthy,
  so the nnls blend gave it real weight, and a handful of exploding rows drove
  the fraction_unbound all-tier blend to RMSE 417.97 and vapour_pressure to
  156.58 against target scales of 0.49 and 0.91. Fixed by clipping predictions
  to the training range ± 2 SD; the full 15-endpoint pass was then re-run and
  **every number above is post-fix.** Per-model metrics were never affected.
- **A second fix.** Blend weights were initially tuned with random K-folds even
  on endpoints whose test split is leave-family-out — tuning on interpolation,
  applying to extrapolation. On radiative efficiency that produced a blend worse
  than its own best member. Folds are now grouped to match the split.
- **Not exhaustively tuned.** Fixed sensible hyperparameters scaled to dataset
  size, no Optuna search, one seed. A serious tuning effort would likely find a
  few more percent, which strengthens rather than weakens the comparison: the
  GNN's 7–30% margins on 11 endpoints are not going to be closed by tuning.
- **Two endpoints not modelled:** `thyroid_in_vitro` (train=29, test=10 — below
  any sane threshold) and `atmospheric_oh_rate` (data unauthorised).
- **n differs slightly from the campaign on two endpoints** (acute_oral_ld50
  2174 vs 2019, melting_point 2166 vs 2150) because my loader drops only
  null-y/null-smiles rows. Percentages are computed within-tier so this does not
  affect them, but the absolute figures are not strictly row-matched there.

---

## Published-benchmark comparison: what can and cannot be claimed

Nate asked whether these models beat the best published model for PFAS and/or
fluorinated compounds. The honest answer is that **no like-for-like published
fluorinated benchmark exists for these endpoints on these splits**, so no such
claim is made here in either direction.

- **The PFAS-specific reference is Bhhatarai & Gramatica, *CADASTER QSPR Models
  for Predictions of Melting and Boiling Points of Perfluorinated Chemicals*,
  Molecular Informatics 2011** (doi:10.1002/minf.201000133). Its metrics could
  not be retrieved in this session — the publisher page returned no content, and
  the related PubMed record (38493737) returned an empty page. Nothing has been
  filled in from memory. **If a CADASTER comparison matters, that paper needs to
  be obtained directly**; it is the obvious first citation for any claim about
  PFAS boiling and melting point prediction.
- **A retrievable fluorinated benchmark, and why it is not a yardstick.**
  *QSPR Using MOLGEN-QSPR: The Challenge of Fluoroalkane Boiling Points* reports
  a 7-descriptor multilinear model with r² 0.9872, **s = 4.70 °C**, r²cv 0.9840
  on 82 C1–C4 fluoroalkanes, and MAE 4.91 °C on an 18-compound fluoropentane
  extrapolation. Set against our 13.07 °C that looks like a heavy defeat. It is
  not a comparison: there is no held-out test set (the statistic is leave-one-out
  on the same 82 compounds the descriptors were selected on), and the chemistry
  is a single narrow homologous series spanning bp −128 to +110 °C. Our 115
  fluorinated test compounds span functionalised, aromatic and surfactant
  fluorochemistry. A tuned linear fit within one homologous series and held-out
  prediction across broad fluorinated space are different problems.

The defensible comparisons are therefore the four OPERA published figures on
their own shipped splits, given in stage 6 — where both the GNN and my
independent tier clear the published numbers.

---

## Recommendations

Ordered by expected value, with the reason each is justified rather than
plausible.

### 1. Authorise the Zenodo Vreact download

`atmospheric_oh_rate` is endpoint 15 and has never been run, in any round, by
any route. Three reasons it is the highest-value single action available:

- It is **the only published model in the project that ships split, weights and
  environment together**, so it is the one endpoint where "did we beat the
  published model" has an unambiguous answer.
- **OH-radical abstraction rate is directly a function of C–H and C–F bond
  strength.** It is the only endpoint in the set where the BDE features have a
  first-principles mechanistic case rather than a correlational one. Every
  endpoint tested so far is one where BDE's relevance was indirect — which is
  the most likely reason the campaign found so little.
- It is 1.8 MB, CC BY 4.0.

If the BDE programme is going to be vindicated anywhere, this is where. If it
fails here too, that is a far stronger negative result than anything in this
report.

### 2. Stop adding DFT features at readout; keep exactly one candidate

Three independent routes and two model classes agree that appending these
features to a graph model does not help and usually hurts (stage 4a–4f).
Specifically:

- **Do not append the 82-feature block**, to anything. It is the worst option on
  every small test cell and the GA declines it when given a free choice.
- **Reduction potential is the one column worth keeping under test** — the only
  feature that is repeatedly non-harmful and occasionally helpful (VP all −5.2%,
  water solubility fluorinated −4.0%, fraction unbound fluorinated −2.3%, least
  harmful on BP).
- **logKaw remains the one useful column in classical/kNN settings** (−2.2% to
  −3.6% inside OPERA's own model), which is a different and narrower claim.

### 3. Reposition BDE as a pretraining objective and sweep it properly

This is the campaign's positive finding and it has had exactly one configuration
tested. `pre(bde)` and `pre(patents_bde)` deliver 8–21% on the fluorinated tier
across six endpoints. What is unknown: pretraining depth and duration, how much
BDE data is needed, whether a multi-task pretrain (BDE + the scalars) beats BDE
alone, and which endpoints it transfers to. A focused sweep here is worth more
than any further feature-engineering work. Constraints already established:

- **Unfrozen only.** Nearly every `,frozen` arm is worse than its unfrozen twin,
  sometimes catastrophically (BP 23.3–25.1 vs 13.07).
- **Do not apply transfer to boiling point, melting point or radiative
  efficiency.** Plain `gnn` wins outright on all three and the transfer arms are
  substantially worse. Train those from scratch.

### 4. Treat vapour pressure as its own architecture problem

It is the only endpoint that disagrees with every general conclusion in this
report: the GNN loses to both my independent tier (+11.7% fluorinated, +12.5%
all) and to Nate's classical tier-C; it is the biggest classical DFT win (−26%
fluorinated); and it is the one endpoint where single DFT features improve the
GNN. Something about VP is better served by descriptor models. Worth one
dedicated investigation rather than being averaged into the platform story.

### 5. Grow the PFAS cells before making any PFAS claim

Every PFAS-cell number in this report and both predecessors is uninterpretable:
boiling point 15, thyroid 14, radiative efficiency 12, melting point 5, vapour
pressure 4, LD50 3, fraction unbound 3. This report has repeatedly shown the
same cells swinging ±50% between arms on identical compounds. `REPORT.md`
section 6 already identified the fix — the `*_2.9_update.csv` files hold ~84 more
boiling-point and ~46 more vapour-pressure compounds at run≥4, near-disjoint
from those used here, taking BP from 15 to ~99 and VP from 4 to ~50. **Until
that is done, the platform has no measurable PFAS performance at all**, only
fluorinated performance, and should be described that way externally.

### 6. Record per-seed results

The campaign CSVs carry no seed-variance column, so the ~3% noise floor used
throughout this report had to be *inferred* from a contradiction between two runs
of the same comparison (radiative efficiency, −1.7% in one arm and +2.3% in
another). That is a weak basis for interpreting every small delta in the
project. Emitting per-seed rows, or a standard deviation column, costs nothing
and would make every marginal claim in this report testable.

### 7. Two things to stop spending on

- **BDE model accuracy.** The noise sweep is flat at ten times the model's real
  error on 6/6 endpoints (stage 4a). More BDE training data will not move any
  downstream number. The BDE models are good enough for every use found so far.
- **More melting-point data.** MP gains only 24% RMSE over a 10× training-set
  increase, against boiling point's 40% (stage 4c). It is near a ceiling that is
  most likely label noise in the measured melting points, not model capacity.

### 8. Debug the watchdog's accounting of "others" — both triggers misfire

**RESOLVED 2026-12-03 09:37. Root cause identified, script rewritten and
tested. This section is kept because the diagnosis is the useful part.**

*Revised after the 03:50 scheduled progress run, which found more than the
utilisation fault I first reported.*

Two symptoms, probably one cause:

- **The utilisation trigger.** `gpu_watchdog.ps1` suspends on `util > 55%`, but
  the measurement includes the training job's own GPU utilisation (~57%, dropping
  to 2% the instant it suspends). It therefore suspended and resumed every 15–30
  seconds through the night.
- **The VRAM trigger is also firing, and should not be.** `_watchdog.log`
  03:22–03:36 records suspends where the *non-training* VRAM reading is
  **6909–8066 MB**, above the raised `VRAM_LIMIT_MB = 6500`, including one at
  util 3%. But live `nvidia-smi` at 03:48 read 3443 MiB / 13% total — below idle
  ComfyUI's ~4.9 GB — so nothing accounts for 7–8 GB being resident.

Either a transient third party exists, or **the watchdog's own accounting of
"others" is wrong, in which case both thresholds are being compared against a
bad number.** The utilisation symptom is consistent with that second
explanation, so these are plausibly the same bug seen twice.

**It was the second explanation. Confirmed by running the query the script
relies on:**

```
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
pid, process_name, used_gpu_memory [MiB]
3140, ...Comfy-Desktop...python.exe, [N/A]
10852, C:\Windows\explorer.exe,       [N/A]
...every row [N/A], ~30 rows...
```

**A GeForce card under the Windows WDDM driver model cannot report per-process
GPU memory at all.** The old script computed `$others = memory.used - $myVram`,
and accumulated `$myVram` behind the guard `if ($v -match '^\d+$')`. Since
every row is `[N/A]`, that guard never matched, `$myVram` was permanently **0**,
and `$others` was therefore **the entire device total including our own
training job**. Both triggers were comparing our own GPU usage against a
"someone else is using the GPU" threshold. One bug, both symptoms:

- the phantom "others using 7708 MB, util 3%" was our own trainer plus ~2.4 GB
  of desktop apps, with no third party present at all; and
- the 15–30 s flapping followed automatically, because device-wide utilisation
  is ~57% while we train and ~2% the instant we are suspended.

A second, independent fault: `$pats` listed the launcher scripts but **not
`gnn_run.py` or `gnn_summary.py`**, both of which hold CUDA. Those workers were
never suspended, so on some jobs the watchdog did not even achieve its stated
purpose while believing it had.

**The fix** (`gpu_watchdog.ps1`, rewritten; original kept as
`gpu_watchdog.ps1.bak-2026-12-03`). Since per-process attribution is
unavailable on this hardware, the script now uses only signals that are
actually measurable:

- **Suspend on device total crossing `SUSPEND_TOTAL_MB = 11500` only.**
  Measured states make this unambiguous: our training + desktop is 7.7–8.1 GB,
  training + ComfyUI resting ~9.2 GB, training + an active generation
  13.9–15.6 GB.
- **Utilisation never triggers a suspend.** It cannot distinguish us from a
  third party while we are running. It is used only as a *resume guard*, where
  it is trustworthy because our own utilisation is ~0 while suspended.
- **Resume requires `RESUME_CONFIRM = 2` consecutive calm polls**, so it does
  not resume into the gap between two queued generations.
- **"Ours" is now the process tree**, not a name list: seed PIDs from `$pats`
  (now including the CUDA workers) plus every descendant, so a worker spawned
  by a launcher is both counted as ours and actually suspended.
- **A heartbeat line logs the raw readings every ~10 minutes**, and
  `-SuspendMB/-ResumeMB/-ResumeUtil/-DryRun` are parameters, so the thresholds
  can be re-derived from real data instead of guessed.

**Tested 09:34–09:37** with two dummy python processes: detection found parent
and child (the old code would have found neither), and a forced
`-SuspendMB 1000` exercised both the suspend and the resume path, after which
the dummies ran to completion on their own — confirming nothing is left frozen.
The test lines in `_watchdog.log` are annotated as such.

**Known limitation, stated deliberately:** a generation that stays under about
3 GB will not be caught. The alternative is a lower threshold, which would
re-create the original bug. If that case matters, the right upgrade is a
rolling-baseline rule — suspend when the device total exceeds its own running
minimum by more than ~5 GB — not a lower fixed limit.

---

## Stage 7 — per-endpoint notebooks, and two findings they surfaced

`claude_overnight/notebooks/<endpoint>.ipynb` — 15 executed notebooks, one per
endpoint, covering **every model built for that endpoint** with explanations:
the three tiers and the split, the applicability-domain coverage of the DFT
features on that test set, the classical tiers A/B/C, the OPERA rebuild and the
published figure, the classical DFT ablation, all 14 GNN arms, the transfer arms
with frozen-vs-unfrozen comparisons, all four probe routes, my open-source tier
with its blend weights, a head-to-head of the best per class, residual analysis
from the saved predictions, and a written verdict. 33 cells each, 8–12 plots,
all executed cleanly. Regenerate with
`python claude_overnight/build_notebooks.py --execute`.

They read the result files rather than re-fitting anything, so they cannot drift
from the numbers in this report. `atmospheric_oh_rate` gets a notebook too,
documenting the one untested endpoint.

Building them surfaced two things no document covered.

### 7a. The arms fail on the *same compounds* — independent evidence, no noise floor needed

The `*_preds.npz` files hold per-compound predictions for every arm, which the
summary CSVs do not. Correlating each arm's absolute error with every other
arm's, per endpoint (mean of the off-diagonal):

| endpoint | mean r | lowest pair | | endpoint | mean r | lowest pair |
|---|---|---|---|---|---|---|
| hlm_clearance | 0.816 | 0.765 | | boiling_point | 0.931 | 0.886 |
| mdr1_efflux | 0.839 | 0.782 | | water_solubility | 0.934 | 0.908 |
| rlm_clearance | 0.862 | 0.810 | | solubility_ph68 | 0.936 | 0.911 |
| ppb_human | 0.871 | 0.823 | | ppb_rat | 0.949 | 0.924 |
| acute_oral_ld50 | 0.882 | 0.851 | | thyroid_in_vitro | 0.962 | 0.919 |
| melting_point | 0.916 | 0.878 | | vapour_pressure | 0.971 | 0.957 |
| fraction_unbound | 0.927 | 0.900 | | radiative_efficiency | 0.978 | 0.960 |

**Across 14 endpoints the mean is 0.912, and no pair of arms anywhere falls
below 0.765.** If the BDE and DFT features carried information the graph did not
already have, the arms receiving them should fail on a *different* subset of
molecules — decorrelated errors. Instead every arm misses the same compounds by
almost the same amount, which is what redundant input dimensions look like.

**This is the strongest form of the central finding, because it does not depend
on any RMSE difference clearing a noise floor.** It also behaves consistently
with the rest of the report: correlation is *highest* exactly where plain `gnn`
wins outright (radiative efficiency 0.978, vapour pressure 0.971) and *lowest*
on the PK/ADME endpoints where pretraining delivers real gains (hlm 0.816,
mdr1 0.839, rlm 0.862). Where extra information genuinely helps, the errors
decorrelate — as they should.

### 7b. `PFAS_CLEAN_RESCORE.csv` — the PFAS cells are even thinner than reported

This file was in `results/` and is cited in **no** report or log entry. It
rescores the PFAS cells twice: `PFAS all`, and `PFAS out-of-sample` — the
compounds remaining once those that appear in the surrogate models' own training
data are removed.

| endpoint | PFAS all | PFAS out-of-sample |
|---|---|---|
| boiling_point | 15 | **13** |
| radiative_efficiency | 10 | **4** |
| thyroid_in_vitro | 7 | **3** |
| melting_point | 5 | **4** |
| vapour_pressure | 4 | **1** |
| fraction_unbound | 3 | **0** |
| water_solubility | 0 | 0 |

**Recommendation 5 is stronger than it was written.** The report already says
every PFAS cell is uninterpretable at n=3–15; on a clean out-of-sample basis
four of the seven endpoints retain **0, 1, 3 and 4** compounds. Vapour pressure
and fraction unbound have effectively no independent PFAS evaluation at all.
Nothing in this project should be described as a measured PFAS result until the
`*_2.9_update.csv` compounds are folded in.

For completeness, the arm ordering on the clean BP cell (n=13) is `gnn+bde`
16.77 < `gnn` 17.79 < `gnn+bde+dft` 20.81 < `gnn+bdescalars` 21.42 <
`gnn+dft` 21.77 — directionally the same as the n=15 cell, and still n=13, so it
changes nothing and is recorded only so it is not re-derived.

---

## What this report does not establish

- **No PFAS-specific conclusion.** Every PFAS cell is n=3–15. Read this report
  as being about fluorinated chemistry (n=48–151 per endpoint), which is what
  the data supports.
- **No comparison to published PFAS models.** See the published-benchmark
  section: the relevant paper was not retrievable, and the one that was is not a
  yardstick.
- **One endpoint of fifteen untested**, and it is the mechanistically most
  relevant one.
- **Single-seed throughout**, in both the campaign and my own tier.
- **The transfer result rests on one pretraining configuration.** The 8–21%
  figures are real but they are one point in a space nobody has explored.

---

## Files

**New, written overnight 2026-12-03:**
- `ROUND25_FINAL_REPORT.md` — this document.
- `claude_overnight/best_models.py` — the independent open-source tier.
- `claude_overnight/consolidate.py` — regenerates the cross-tier tables.
- `claude_overnight/results/*_claude.csv`, `CLAUDE_ALL.csv` — per-endpoint results.
- `claude_overnight/PERFEAT_SUMMARY.csv`, `PLATFORM_COMPARISON.csv` — the tables
  in stages 4f and 6.
- `claude_overnight/notebooks/*.ipynb` — 15 executed per-endpoint notebooks
  (stage 7), one per endpoint, every model with explanations.
- `claude_overnight/build_notebooks.py` — regenerates and re-executes them.
- `claude_overnight/audit_docs.py` — coverage audit of `results/` against the
  documents; this is what found `PFAS_CLEAN_RESCORE.csv` undocumented.
- `gpu_watchdog.ps1` — rewritten (recommendation 8); original preserved as
  `gpu_watchdog.ps1.bak-2026-12-03`.
- `ROUND25_PROGRESS_LOG.md` — appended run-by-run record of the whole night.

**Pre-existing, relied on here:** `REPORT.md`, `OPERA_REBUILD.md`,
`GNN_REPORT.md`, `results/GNN_ALL.csv`, `results/ABLATION_ALL.csv`,
`results/CROSS_ENDPOINT_SUMMARY.csv`, `results/REPRODUCTION.csv`,
`results/APPLICABILITY_DOMAIN.csv`, `results/*_perfeat.csv`,
`results/*_noise.csv`, `results/*_nodebde.csv`, `results/*_curve.csv`.

**Sources for the published-benchmark section:**
- [CADASTER QSPR Models for Predictions of Melting and Boiling Points of Perfluorinated Chemicals](https://onlinelibrary.wiley.com/doi/10.1002/minf.201000133) — not retrievable this session
- [Environmental impact of PFAS: Filling data gaps using theoretical quantum chemistry and QSPR modeling](https://pubmed.ncbi.nlm.nih.gov/38493737/) — not retrievable this session
- [QSPR Using MOLGEN-QSPR: The Challenge of Fluoroalkane Boiling Points](https://www.molgen.de/download/pubs/MolgenQsprFluoroAlkaneJCICS.pdf) — read in full
