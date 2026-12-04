# The six papers — benchmark candidates, fully specified

Published-model hunter, returned 2026-11-25. Every entry read from the paper or
the deposited code. Confidence: **V** = read the text or opened the code.

The selection rule was the one set in the rules file: public code or weights, a
**stated split**, and a **reported test size.** A performance number without a
split is unusable for comparison, and about half the published work in this
space fails that test.

---

## The six

### 1. CATMoS acute oral LD50, inside OPERA v2.5
Mansouri et al., *EHP* 2021, doi 10.1289/EHP8495. MIT, `github.com/NIEHS/OPERA`.

**R² 0.65, RMSE 0.49 log units** on a **2,895-compound evaluation set** (train
8,994, curated total 11,992). 772 of those are experimental fluorinated.

**The split is the strongest validation design in the whole set.** Records were
ordered by the five endpoints and every fourth record assigned to evaluation,
explicitly *without* supervised structure-based sampling — and the evaluation
labels were **blinded**, hidden inside a 48,137-structure prediction set. Nobody
can accuse the number of leakage. The model itself is a consensus over **139
submitted models from 35 groups** (32 for very-toxic, 33 non-toxic, 26 EPA
category, 23 GHS category, 25 LD50), so there is no single descriptor set.

### 2. CaliciBoost, Caco-2 permeability
arXiv 2506.08059. Code **and pretrained weights** at `github.com/Calici/CaliciBoost`.

**MAE 0.2560, RMSE 0.3224, R² 0.7788, Pearson 0.8839** on the **TDC-provided
scaffold split** of Caco2_Wang — 182 test compounds, 728 train. A second
evaluation on OCHEM (5,481 total, 1,095 test) gives MAE 0.3530, R² 0.6120.

**The cleanest drop-in target in the list**, because the split is a scaffold
split supplied by a third party rather than chosen by the authors. Descriptors:
PaDEL top features into XGBoost via AutoGluon, selected by permutation
importance and SHAP. Worth noting as a fact about the paper: **3D descriptors
cut MAE by 15.7 % against 2D alone.**

### 3. OPERA 2018 physicochemical suite
Mansouri et al., *J. Cheminform.* 2018, 10, 10. MIT, `github.com/kmansouri/OPERA`.

Random 75/25, PaDEL 2.21 1D/2D only, genetic-algorithm descriptor selection,
distance-weighted kNN. Every endpoint reports an exact test n with both R² and
RMSE in one table — which is why it is here despite the random split being its
weakness. It is the published incumbent for logKow.

| endpoint | descriptors | test n | test R² | test RMSEP |
|---|---|---|---|---|
| LogP | 9 | **3,513** | 0.86 | 0.78 |
| BP | 13 | 1,358 | 0.93 | 22.08 |
| VP | 12 | 679 | 0.92 | 1.00 |
| WS | 11 | 1,066 | 0.86 | 0.86 |
| MP | 16 | 2,167 | 0.74 | 52.27 °C |
| LogHL | 9 | **150** | 0.85 | 1.82 |
| LogKOA | 2 | 68 | 0.96 | 0.68 |
| **LogKOC** | 12 | **184** | **0.71** | 0.61 |
| LogBCF | 10 | 157 | 0.83 | 0.64 |
| LogOH | 13 | 176 | 0.83 | 1.23 |
| RBiodeg | 10 | 411 | BA 0.79 | — |

**The softest targets are LogKOC** — test n 184, and the largest train-to-test
R² drop of any endpoint, 0.81 down to 0.71 — **and LogHL at n 150.**

Two things the 2018 paper does **not** contain: any pKa or logD model, and any
Henry's-law model other than LogHL.

### 4. Feinstein et al. / AI4PFAS
*JCIM* 2021, 61, 5793, doi 10.1021/acs.jcim.1c01204. MIT,
`github.com/AI4PFAS/AI4PFAS`.

**DNN + Mordred R² 0.658; RF + Mordred R² 0.647.** Both **random and stratified**
splits are deposited as `data/preprocessed/random` and `.../stratified` — there
is no scaffold split in the deposit.

Training set verified by downloading it: **LDToxDB, 13,329 compounds, 832 with
nF>0**, of which about 479 carry CF2 or CF3. Sources CATMOS 10,646 / IT 1,580 /
TEST 1,103. The PFAS exact-match subset is 59 and the "PFAS-like" subset 518.
`pfas8k-classified.csv` is 7,882 rows, all fluorinated and **unlabelled** — a
prediction set, not training labels.

**This is the one model in the set that is both PFAS-motivated and fully
reproducible.** One gap: the paper itself is paywalled, so the R² figures come
from an Argonne presentation deck and the split names from the repository
directory structure. **If institutional ACS access is available, this single
paper is the highest-value thing to pull** — it would move the entry from
reported to verified and give the per-split breakdown.

### 5. ApisTox, honey-bee acute toxicity
Adamczyk & Ludynia, arXiv 2503.24305; dataset arXiv 2404.16196. Code at
`github.com/j-adamczyk/ApisTox_bee_toxicity_ML_prediction`, data on GitHub and
Zenodo 10.5281/zenodo.13350981.

**Two adversarial splits, which is better discipline than most of this field:**
MaxMin maximum-diversity on ECFP4 Tanimoto, and a **time split** by PubChem
literature date. Test ~207 molecules per split.

MaxMin: WL-OA graph kernel **MCC 0.49, AUROC 83.95 %**; best fingerprint Avalon
MCC 0.48 ± 0.03. Time split: ECFP MCC 0.48 ± 0.02, AUROC 78.16 %. GNNs are
**weak** here, best MCC around 0.35, and the pretrained models — MAT, R-MAT,
GROVER, ChemBERTa, Mol2Vec — also underperform plain fingerprints. Accuracy is
deliberately not reported, which is the right call on an imbalanced set.

**1,035 compounds — a correction to our record of "roughly 300 pesticides" —
with label balance 296 toxic / 739 non-toxic.** Weak incumbent, good split
discipline already in place, so a win here would be credible rather than
arguable.

### 6. SurfPro
*Digital Discovery* 2025, doi 10.1039/D4DD00393D. Code at
`github.com/BigChemistry-RobotLab/SurfPro`, data Zenodo 10.5281/zenodo.14931937.

**Stratified by surfactant type** — StratifiedShuffleSplit for the test set,
StratifiedKFold for the rest, 10 folds. Not scaffold, not cluster. **Test set
140 surfactants.** pCMC MAE 0.24 / RMSE 0.35; γCMC MAE 2.31 / RMSE 3.41 mN/m;
Γmax MAE 0.33×10⁻⁶ / RMSE 0.57×10⁻⁶; pC20 MAE ≈0.26 / RMSE ≈0.36. They report
no R² for their own models.

Surface tension and CMC are the actual decision-makers for the whole
fluorosurfactant-replacement route, which is why it is in the six despite the
caveat: **977 of 1,624 structures carry labels imputed by the paper's own
AttentiveFP ensemble.** They are separable — **imputed rows carry a non-zero SD
and literature rows carry SD = 0.0** — so a reproduction must filter on SD = 0.0
or it trains on model output.

---

## A seventh, if there is room

**PolymerBenchmark2026**, arXiv 2609.27036, `github.com/rlearsch/PolymerBenchmark2026`.

Not a model but a **split protocol with four defined tasks**: five-fold CV
partitioned by unique PSMILES; learning curves on fixed validation and test;
grouped by five to ten distinct monomers; and an **architecture-held-out
extrapolation task** that trains on homopolymers and alternating copolymers and
tests on random and block. It already reports Polymer Chemprop (Tg RMSE
34.7 ± 0.6 °C), PPG (36.7 ± 0.8), polyBERT (37.9 ± 1.8), RF-RDKit (39.7 ± 1.5)
and, for scale, GPT-o3-mini zero-shot at 70.4 and GPT-4o at 73.5 on identical
folds. **Reporting against its folds costs almost nothing and buys a lot of
credibility.**

---

## Reported performance that is an artefact of the split or the fit

**Dielectric strength of insulating gases — both papers.** Wang, Li et al.,
*Sci. Rep.* 12, 7318 (2022) fits its coefficients on 30, 60, 90 or 137 randomly
chosen compounds and then **evaluates on the full 137, which contains the
fitting data.** So the headline 14.69 % average relative error and the "57 of
137 within 10 %" are **in-sample fit statistics, not predictions.** The 2023
successor in *Appl. Sci.* 13, 4318 does the same on 168 compounds, and its data
availability statement is literally *"No data is shared by the authors"* — so
the fit cannot even be audited. Treat both as fitted correlations rather than
models.

**That makes it the most attackable target in the project**, because dielectric
strength genuinely is the decision-maker for SF₆ replacement and the incumbent
is two or three descriptors fitted in-sample. The obstacle is structural: the
compound lists exist only as **SI figures**, so reconstructing the 137-compound
set means reading images.

**PFAS soil sorption — Alulema-Pullupaxi, Apul et al., *ESPI* 2026, doi
10.1039/D5EM00532A.** The clearest split artefact found, and it is
self-documented: as predictors are added, **validation R² rises from 77.9 % to
84.9 % while the external R² collapses from 52.4 % to 19.2 %.** An ANN variant
reaches 84.9 % validation and 29.4 % external. Anyone quoting the 84.9 % is
quoting overfit.

And a finding inside it worth more than the model: **its lead descriptor SP-3
correlates with molecular weight at R² = 1.00.** The best published molecular
descriptor for PFAS sorption is molecular weight wearing a connectivity index's
clothes. That is a weak single-descriptor incumbent on a real endpoint.

**Brozos CMC R² 0.94** — random 85/15 over 429 surfactants dominated by
homologous series. A random split over a homologous series is an interpolation
grid. Compare against SurfPro's stratified 140-compound test instead.

**polyBERT's "unseen" 20 %** is used to fit the meta-learners. It is a
validation set, not a test set, whatever it is called. polyBERT has the best
artefact deposit of anything here — **trained weights on HuggingFace at
`kuelumbus/polyBERT`** — but its Tg metrics live only in supplementary tables,
so treat it as a baseline to call rather than a benchmark to beat.

**Dawson serum half-life has no test set at all.** The paper says plainly that
"insufficient data were available to formulate a test set." Its 86.4 % is a
ten-fold-CV figure and should never be tabled beside a test-set number. And the
right y-randomisation baseline is **50.2 % — between chemicals within species —
not the 31.7 % all-values figure** our record carried. Against the correct
baseline, 86.4 % on 11 compounds is a far smaller claim than it looks.

**SolNet2 is the useful counter-example rather than an offender.** Same data,
same model: **F1 0.935 ± 0.003 on a random split against 0.725 ± 0.137 when
split by solvent.** Cite it whenever anyone argues that split choice is a detail.

---

## Corrections to our own records

- **Fabregat-Palau PFAS sorption: 47 PFAS, not 51**, and 1,227 entries after
  outlier removal, not 1,274. Metrics are **NRMSE 0.07 and RPD 3.16** — the
  paper reports **no R² and no RMSE** for its stacking model, and no test size.
  No code released. Its logKOW input is **XLogP3 v3.0, a predicted value**, and
  its soil gaps are KNN-imputed from SoilGrids, so the model trains on
  QSPR-filled inputs on both sides.
- **SurfPro: 1,624 structures, not 1,503. And the licence is CC BY 3.0, not
  CC BY-NC-SA 4.0** — which removes the non-commercial problem we had recorded
  against it.
- **Dawson: 15 predictors, not 16**, and the paper states its accuracy as both
  86.1 % and 86.4 % without reconciling them. In-domain coverage is 4,136 across
  species and 3,890 for humans, not 4,221. Per-bin record counts are not
  published, so **label balance is unavailable.**
- **Kamal et al. models no hole injection barrier at all.** We had recorded this
  as a deposit gap; it is a gap in the paper. It also reports **no chain-bandgap
  test metrics and no test n** for any endpoint.
- **Walters & Lyon predicts heat release capacity only. There is no
  group-contribution LOI model in that report.** LOI appears solely in Figure 6
  as a plot against measured ηc, with a self-extinguishing threshold of ηc ≈
  550 ± 100 J/g·K against UL-94 at ≈300. Its CF2 and CF3 group contributions are
  explicit at 1.8 and −14.8 kJ/mol·K, **eight of its forty-plus groups are
  derived from a single polymer each**, and the report states its own polymer
  count as 80, 100-plus and 200-plus in three different places.
- **`par.nsf.gov/servlets/purl/10496338` is Yan et al., *Appl. Phys. Lett.* 122,
  251902 (2023), not Qiu et al.** Formulation-level confirmed: 56 flame
  retardants giving 163 LOI combinations, with the Morgan fingerprint
  **concatenated with the flame retardant's molar ratio.** Fluorine is never
  mentioned in it.
- **Bee toxicity is 1,035 compounds with two adversarial splits and public
  code**, not "roughly 300 pesticides."
- **The OPERA Clint two-stage claim is unverified and probably wrong.** The paper
  covering fraction-unbound and Clint is Pore & Roy, *Digital Discovery* 2024,
  doi 10.1039/D4DD00082J — **not OPERA** — and its Clint model is a *single
  binary classifier* binarised around the mean, with test ACC 0.709, F1 0.715,
  MCC 0.419. OPERA's ADME models are not described in the 2018 paper at all.
- **Evangelista hTTR: the split is structure-based**, a PCA score on PC1 taken
  per class at two-thirds to one-third — not random. Classifier test n **39** (82
  train), regression test n **20** (43 train). ACC 0.89 train / 0.85 test, AUC
  0.85; regression R² 0.81, Q²loo 0.77, Q²F3 0.82 with **no RMSE reported**.
  **No model code** — the QSARs run only inside a beta web tool. And the one
  paper in the set that states its salt handling: **11 salts and organometals
  explicitly excluded**, 134 → 123, then 2 outliers → 121, label balance 74
  active / 49 inactive.

---

## The soil-sorption premise, answered against my own brief

I briefed that the published model's variance is dominated by soil features,
and asked for confirmation or refutation. **Both papers refute it. Molecular
features dominate.**

PSSM's SHAP ranking is molecular weight first, then organic carbon, then
logKOW, then charge density, then CEC. The 2026 RSC paper puts its molecular
descriptor SP-3 at **68–95 % of main effects**, with soil organic carbon at
1–2 % and CEC under 0.2 %.

So a molecule-only model is **not** ruled out. But the external R² of 19–52 %
says the molecule-only version generalises badly across soil populations. The
honest description is **molecule-dominated but externally fragile**, and whether
that counts as viable is a judgment call rather than a finding. Note also that
PSSM's abstract calls charge density minor while its own text ranks it fourth.

A structure-hygiene point that any reproduction must match: **Fabregat-Palau
uses an effective molecular weight at a given pH and a net molar charge** — it
models the speciated anion, not the neutral structure. Reproducing it against
neutral-species descriptors would make the comparison meaningless.

---

## LOI has no molecular-level incumbent

Walters & Lyon models heat release capacity, not LOI. Yan et al. models
formulations, not repeat units. So there is no published molecular-level LOI
model to beat — which under the abstraction-trap rule looks like a gap rather
than a dead endpoint, but the search did not find the model either way. Reported
as open.

---

## Provenance gaps where the finding is that the paper does not say

**polyBERT** cites PolyInfo but never names it as the property-data source,
gives no release version, and mixes experimental and computational labels across
its 29 properties with no per-row flag. **SolNet2** says "manually curated from a
plethora of published works" — no version, no per-record source. **Dawson** uses
OPERA logKOA and OPERA vapour pressure as predictors, so predicted inputs again.
**DeepTox and Tox21** label as active / inactive / **inconclusive-or-not-tested**,
and not every compound was run on every assay, so the sparsity pattern itself is
informative and leaks.

---

## Structures that are not machine-readable

**Dielectric strength, both papers** — structures exist only as SI figures.
**Walters & Lyon** is repeat-unit level with no structure file. **Yan et al.** is
formulation level. The polymer models — polyBERT, Kamal, GREA, PolymerBenchmark —
all use PSMILES and handle copolymers by composition weighting rather than
dropping them.

---

## One ask

**ACS access for `10.1021/acs.jcim.1c01204`** (Feinstein). It is the only
PFAS-motivated fully reproducible model in the six, and the paywall is what
keeps its split description and per-split R² breakdown at reported rather than
verified. One pull closes it.

Also left genuinely open: **CYP inhibition.** Only aggregate benchmark pointers
were found — no specified model.
