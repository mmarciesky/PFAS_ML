# Handoff report — using Nate's DFT/ML features in a PFAS screening model

For whoever picks this up next. Everything referenced here lives in
`C:\Users\nateb\Documents\ML\Fables_attempt`. Scripts are numbered in run
order; each writes a report into `reports/`.

**The goal:** Nate has a DFT pipeline and seven ML models that predict its
output. He wants them used as inputs to a model that actually helps someone
screen PFAS and PFAS replacements — on hazard, or on whether the replacement
still does its job. Replacements are deliberately less fluorinated, sometimes
a single F, so the platform must work across the whole fluorination range.

---

## 1. What was verified, and what to trust

All seven models load and every feature width matches what the model expects
(`01_verify_assets.py`). Use these, from `ML_Models/`:

| model | trained | features | holdout |
|---|---|---|---|
| BDE (XGBoost) — use `ML_Models/ML_Models/` | 2026-10-01 | 6147 | MAE 1.065, R² 0.984 |
| dipole_moment | 2026-11-06 | 2240 | MAE 1.149 D |
| homo_lumo_gap | 2026-10-01 | 2059 | MAE 0.193 eV |
| oxidation_potential | 2026-10-02 | 2050 | MAE 0.233 V |
| reduction_potential | 2026-11-06 | 2236 | R² 0.658 (CV) |
| logKow (ElasticNet) | 2026-10-01 | 2060 | MAE 0.270 |
| logKaw (Ridge) | 2026-10-01 | 2060 | MAE 0.598 |

**Two traps.** `predict.py` defaults to `model_dir='ML_Models'`, which from the
project root loads the **August** BDE model (MAE 1.357), not the October one
(1.065). And `property_utils.py` warns that a charge class the encoder never
saw silently becomes an all-zero block — this fires on cations, 252 of them in
the LD50 set.

Feature assembly in bulk is validated: `05_build_matrix.py` spot-checks 48
predictions against Nate's own `predict_with_confidence` and aborts on any
mismatch above 1e-3. Reuse that pattern; do not hand-roll feature blocks
without it.

### The BDE model is the strongest asset, and the key number was never measured

`02_bde_audit.py` retrained from scratch with Nate's hyperparameters, 5 folds
grouped by parent molecule:

- Independent out-of-fold MAE **1.036**, R² **0.984** — reproduces his 1.145.
- Baselines measured, not assumed: training mean 13.384; mean per bond type
  4.679 (R² 0.847); per bond type × solvent 4.612. So the model cuts error
  **4.5×** below bond-type lookup. It is not coasting on C–F being stronger
  than C–C.
- `baseline_cv_mae = 1.389` in his metadata matches none of those, so it came
  from an untuned model in the Optuna notebook. It measures tuning gain, not
  problem difficulty.
- **Weakest-bond ranking, out of sample, never previously measured:** 91.7%
  top-1 correct across 1,336 parent×solvent groups (90.1% for C–F only),
  median within-molecule Spearman 0.996. When wrong, the named bond sits a
  median 0.88 kcal/mol above the true weakest (0.49 for C–F) — chemically the
  same answer.

That ranking table is the figure that should represent this model.

Weak spots: C–P (MAE 2.58, n=68), C–Cl (2.14, n=58), H–O (1.97), F–S (11.10,
n=6 — no data, ignore).

Out-of-fold predictions for all 12,142 bonds: `oof/bde_oof_predictions.csv`.

---

## 2. The method developed — reuse this, it is the transferable part

Comparing "baseline" against "baseline + features" is not enough, for two
reasons that bit us.

**Reason one: you need to know what you could have detected.** Compute a
minimum detectable effect first. It is not a formula — it is the measured
wobble of the paired difference:

```
SE  = SD(per-molecule difference in absolute error) / sqrt(n_clusters)
MDE = 2.8 x SE          (1.96 + 0.84: two-sided 5%, 80% power)
```

Pair on identical molecules, folds and seeds — shared label error and shared
hard molecules cancel in the difference, which is the only reason a 1% effect
is detectable at all. Bootstrap **clusters**, never molecules: PFOA and PFNA
are one piece of evidence.

**Reason two: adding columns costs something even when they are worthless.** A
boosted tree spends splits on junk features and gets slightly worse. So run a
third arm with the same feature columns **shuffled between molecules**:

```
null  - baseline  =  dilution cost (price of N extra columns)
treat - null      =  information the columns carry   <-- the real question
treat - baseline  =  both, tangled
```

Measured dilution cost in our runs was +0.003 to +0.008 MAE. Large enough to
swallow a real effect. The null arm also audits for leakage — if shuffled
features *improve* the model, something leaks. (Note: a null arm coming out
*worse* is expected and is not a leak. I initially mis-coded that test as
two-sided; `reports/06_mde.txt` verdict lines are wrong for this reason and
`07_contrasts.py` supersedes them.)

Working implementation: `06_mde.py` (fits the arms) and `07_contrasts.py`
(separates the contrasts from saved per-molecule errors, no refitting).

**Also measure the label floor before anything else.** `04_label_noise.py`
pulled repeat measurements from the record-level EPA rat-oral file: pooled
within-chemical SD **0.322 log units**, so irreducible MAE ≈ **0.243**. No
model beats that, and every effect size has to be judged against the headroom
above it. Watch the censoring: 3,855 of 13,485 records read "> 5000 mg/kg" and
must be dropped, not averaged in.

---

## 3. The LD50 attempt — what happened and why it stalled

Endpoint: rat acute oral LD50 from `ldtoxdb-classified.csv`, 13,328 unique
structures. Baseline 214 RDKit descriptors. Features: the six predicted
properties. Folds and bootstrap on sphere-exclusion clusters at Tanimoto 0.35.

Information contrast (treatment vs null; negative = features help):

| set | n | clusters | baseline MAE | MDE | effect | 95% CI | P |
|---|---|---|---|---|---|---|---|
| all | 13,328 | 3,577 | 0.4504 | 0.0020 | −0.0025 | [−0.0040, −0.0011] | 1.000 |
| fluorinated (has_F) | 842 | 345 | 0.5693 | 0.0149 | +0.0077 | [−0.0027, +0.0179] | 0.076 |
| in domain, all six | 221 | 75 | 0.4973 | 0.0264 | −0.0023 | [−0.0232, +0.0132] | 0.627 |
| in domain, partition | 628 | 224 | 0.4264 | 0.0108 | **−0.0109** | [−0.0186, −0.0035] | **0.998** |

> ### ⚠ THIS PARAGRAPH IS REFUTED — SEE SECTION 10 BEFORE USING IT
> Set D is **40% non-fluorinated** (251 of its 628 molecules contain no
> fluorine). Restricted to fluorinated molecules the effect drops threefold,
> loses significance, and the deployable contrast turns **significantly
> worse**. The "6% of achievable improvement" figure also mixes reference
> points. Section 10 has the corrected numbers.

~~**The features do carry real information** — the last row is a genuine signal
with a confidence interval clear of zero, and it sits in the replacement-like
space the platform must screen. But it recovers 0.0109 of 0.1834 available
headroom: about **6% of the achievable improvement**. Real, far too small to
carry a platform.~~

**The experiment was not underpowered.** Floors ran 0.4%–2.6% of baseline on
three of four sets. The effects are genuinely small.

### The diagnosis — this is the finding that matters most

Stratifying by fluorination (`09_strata.py`) shows domain coverage **rising**
with fluorine count while label counts **fall**:

| stratum | n | clusters | in partition domain | in all six |
|---|---|---|---|---|
| no F | 12,486 | 3,403 | 2.0% | 0.0% |
| 1 F | 262 | 150 | 17.6% | 9.2% |
| 2–3 F | 424 | 170 | 55.2% | 31.8% |
| 4–6 F | 111 | 62 | 55.0% | 34.2% |
| 7–12 F | 28 | 22 | 67.9% | 42.9% |
| 13+ F | 17 | 6 | 100.0% | 70.6% |

> **Where the labels are, the DFT models are out of domain. Where the DFT
> models are in domain, there are almost no labels.**

Not a wrong-endpoint problem and not a power problem. An anti-correlation
between label coverage and model coverage.

Compounding it: of 13,328 molecules only **24** have a perfluoro chain of 4+
carbons, in **9** clusters. The legacy-PFAS half of the platform cannot be
measured on this endpoint at all — its detection floor is 6.1× wider than the
replacement half's. Any pooled MAE is set almost entirely by the replacement
side. **Report stratified or not at all.**

Also retire `has_F` as a PFAS filter. 842 molecules have fluorine; only 472
are PFAS under OECD 2021 (≥1 fully fluorinated CF2/CF3), and 370 of the 842
are single-CF3 pharmaceuticals and agrochemicals. `08_chain_length.py`
implements the OECD definition and the longest-perfluoro-chain calculation;
results in `matrix/chain_length.csv`.

Two worries checked and cleared: the baseline is *not* just molecular size
(size+chain alone scores MAE 0.57–0.68 against 0.43–0.52 for all 214
descriptors), and the domain filter does *not* truncate chain length — it
retains 100% of chain-4+ molecules and discards short ones.

---

## 4. The better endpoint — surfactant application properties

This is where I would go next, and it addresses the half of Nate's platform
that nobody models: **does the replacement still do the job?**

### The data

**SurfPro** — a curated surfactant property database, open access.
- GitHub: `https://github.com/BigChemistry-RobotLab/SurfPro` (clone, ~2 MB)
- Paper: *SurfPro – a curated database and predictive model of experimental
  properties of surfactants*, RSC Digital Discovery 2025, DOI
  `10.1039/d4dd00393d` (open access)
- Mirror: Zenodo NORMAN-SLE-S129, `https://zenodo.org/records/15861809`
- `data/surfpro_literature.csv`: **1,503 surfactants** from 223 literature
  sources, with **1,359 pCMC**, 932 air–water surface tension at CMC, 700
  Γmax, 679 Amin, 707 π_CMC, 636 pC20. Columns include SMILES, InChI,
  surfactant type, temperature, and a reference per measurement.
- SurfPro2 exists (RSC DD, ~1 month old) as a relational version — worth
  checking for more entries.

I profiled it (container-side; annotated copy at `/home/claude/` in that
session, trivially regenerated):

```
fluorinated with pCMC                50
perfluoro chain length distribution  chain 4: 8   chain 5: 4   chain 6: 22
                                     chain 7: 3   chain 8: 8   chain 10: 1
their pCMC                           1.48 to 6.52, mean 3.09
types                                non-ionic 21, anionic 17, cationic 4,
                                     gemini cationic 4, mixture 4
non-fluorinated with pCMC            1,309   pCMC mean 3.14, sd 1.08
```

Included are perfluoroheptanoate salts (pCMC 1.48–1.54), C8 perfluoro
sulfonates and carboxylates, fluorotelomer non-ionics, and gemini cationics.

### Why this endpoint is structurally better than LD50

1. **46 of the 50 fluorinated surfactants sit at chain ≥ 4** — precisely the
   range LD50 lacked entirely (24 molecules, 9 clusters). The legacy-PFAS end
   is actually populated here.
2. **1,309 hydrocarbon surfactants give the training mass**, on the *same*
   property scale (pCMC mean 3.14 vs 3.09, sd 1.08 both). Fluorinated and
   hydrocarbon surfactants lie on one physical continuum, so broad training
   transfers.
3. **logKow is not incidental here, it is the governing quantity.** CMC is set
   by the free energy of moving the tail from water into the micelle core —
   a partition free energy. A fingerprint cannot encode that a CF2 contributes
   roughly 1.5 CH2-equivalents of hydrophobicity; a logKow value does.
4. **It is the question a replacement screen must answer.** You have a
   fluorosurfactant that works; you need a fluorine-free one with matching CMC
   and surface tension. That is a prediction problem, and nobody has built it
   with fluorine-aware physical descriptors.
5. Three perfluoroheptanoate salts differing only in counterion (K, Na, Li)
   report pCMC 1.48 / 1.52 / 1.54 — a built-in replicate spread of 0.06,
   useful for a label-noise estimate.

### The experiment I would run, specified

Sharper than "do the features help", because it pits the DFT feature against
the cheap descriptor that does the same job:

> **Does Nate's DFT-derived logKow beat RDKit's Crippen logP as a pCMC
> feature, specifically on fluorinated surfactants?**

Crippen logP is an additive atom-contribution scheme and is known to handle
fluorocarbons badly. A DFT-grounded logKow should win exactly there and
nowhere else. That is a narrow, falsifiable, mechanistically motivated claim.

Design:
- Target `pCMC`, n = 1,359. Include `Temp_Celsius` as a covariate.
- Arms: baseline descriptors (Crippen logP included) / + Nate's logKow and
  logKaw / + the same two shuffled. Same folds, same seeds.
- Cluster on Morgan-fingerprint sphere exclusion as in `05_build_matrix.py`;
  split folds and bootstrap on clusters.
- **Report stratified**: all surfactants, fluorinated only, chain ≥ 4 only.
  Compute a separate MDE per stratum — with 50 fluorinated molecules the
  fluorinated floor will be wide, and that number must be stated up front.
- Head-to-head variant: drop Crippen logP from the baseline and swap in his
  logKow, same column count. No dilution confound, direct substitution.
- Add BDE summaries (weakest C–F, weakest overall, spread) as a second feature
  block — untested anywhere so far, and from the strongest model.

### The gate to check first

**Run his six property models over all 1,503 SurfPro SMILES and report
applicability-domain coverage, stratified by fluorination.** If the models are
in domain for the 50 fluorinated surfactants but not the 1,309 hydrocarbons,
this endpoint has the same anti-correlation as LD50 and the design must change
(train on hydrocarbons with cheap features, apply DFT features only to the
fluorinated stratum). If coverage is reasonable on both, run the experiment as
specified.

This check is maybe 20 minutes of work and it decides everything. Do it first.

### Second-ranked endpoint, if the gate fails

**EPA PFAS thyroid in-vitro screen** — 165 PFAS samples across nine assays
covering seven thyroid hormone system targets. Every compound is a PFAS, so
there is no dilution by irrelevant chemistry.
- Data: `https://pasteur.epa.gov/uploads/10.23719/1528672/Degitz_Thyroid_PFAS%20screening_230203.xlsx`
- Catalogue entry: `https://catalog.data.gov/dataset/pfas-in-vitro-data-set`
- Paper: Degitz et al., *Toxicology in Vitro* 95:105762 (2024), DOI
  `10.1016/j.tiv.2023.105762`
- Single-concentration screen plus concentration-response for actives.

Caveat to resolve before committing: 165 compounds will collapse to far fewer
independent clusters, so the detection floor may be wide. Count clusters
first. Related EPA sets worth pulling for more n: the hNIS (sodium iodide
symporter) inhibition screen of the ToxCast PFAS library, and the 430-PFAS /
74-PFAS prioritised libraries.

Other families worth a look, in rough order: reductive defluorination extent
(UV-sulfite, electrochemical) where BDE is the governing quantity; FABP and
transthyretin binding (legacy PFAS bind FABP1 selectively, alternatives bind
all isoforms — a structure-driven distinction); Koc and GAC/ion-exchange
sorption for treatability. An independent agent was also asked to survey
these; its findings go to `audit/AGENT_REVIEW.md`.

---

## 5. Honest list of what I got wrong

Worth knowing so it is not repeated.

1. **Suspected the BDE R² was an artifact of bond-type separation.** Measured
   it; bond-type lookup gives R² 0.847 and the model 0.984. I was wrong and
   the model is genuinely strong.
2. **Coded the null-arm leak test two-sided.** A null arm coming out worse is
   expected dilution. The verdict lines in `reports/06_mde.txt` are wrong;
   `07_contrasts.py` is correct.
3. **Declared the dataset empty of relevant molecules** because I equated PFAS
   with long-chain perfluoroalkyl. Replacements are *designed* to be lightly
   fluorinated, so the single-CF3 molecules are on target. Nate caught this.
   `09_strata.py` is the correction.
4. **Under-sold the one real signal** (set D) as a narrow slice when it sits
   squarely in the replacement space.
5. **A broken line in `08_chain_length.py`** prints "size explains N% of what
   the full baseline achieves" with values above 100%; the formula fails when
   size-only MAE exceeds full MAE. Ignore that line, use the table.

---

## 6. File inventory

```
00_LAB_NOTEBOOK.md              full narrative, every step and number
00a_ORDER_OF_OPERATIONS.md      why each step ran, in order
00_minimum_detectable_effect.md the MDE explainer and decision tree
HANDOFF_REPORT.md               this file
01_verify_assets.py             model loading and feature-width gate
02_bde_audit.py                 BDE reproduction, baselines, ranking test
03_profile_labels.py            label-file inventory
04_label_noise.py               label noise from repeat measurements
05_build_matrix.py              modelling matrix + domain + clusters
06_mde.py                       three arms, MDE
07_contrasts.py                 dilution / information / combined contrasts
08_chain_length.py              OECD PFAS definition, chain length, worries
09_strata.py                    stratified reporting, the coverage finding
reports/                        one text report per script
matrix/                         modeling_matrix.csv, chain_length.csv, columns.json
mde/                            per-molecule errors, contrasts.csv, summary.csv
oof/                            bde_oof_predictions.csv
labels/                         ld50_rat_oral_aggregated.csv
audit/                          independent agent review
```

Run anything with
`C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe Fables_attempt\<script>.py`
from `C:\Users\nateb\Documents\ML`. Scripts 06 and 08 use the GPU and fall
back to CPU.

---

## 7. If I had one sentence

The BDE model is good enough to build on and its weakest-bond ranking is the
result to publish; the six scalar properties carry real but small information
for toxicity; and the reason is that label coverage and DFT domain coverage
point in opposite directions — so the next move is an endpoint where
fluorinated molecules actually carry measurements, with surfactant CMC the
best candidate because there the partition coefficients are the governing
physics rather than an extra column.

---

# 8. Endpoint catalogue — all paths

Added after a wider literature sweep. Organised by **which of Nate's
properties the endpoint actually exercises**, because that is what decides
whether his features are governing physics or decoration.

Everything below is a dataset I confirmed exists in a published source, with
counts as reported. Where I could not confirm a download location I say so.

---

## 8.1 The strongest single lead — zebrafish developmental toxicity

**Why this jumped to the top.** The EPA-library zebrafish screens report that
**low PFAS volatility was associated with developmental toxicity (p < 0.01),
while no association was detected between bioactivity and five other
physicochemical parameters.** Volatility is logKaw. Out of six physicochemical
descriptors tested by the original authors, the only one that mattered is the
exact property Nate has a DFT-grounded model for.

That is a published, specific, mechanistically motivated hook. The claim to
test is narrow and falsifiable:

> **Does Nate's DFT logKaw predict zebrafish developmental toxicity better
> than the volatility proxy the original authors used?**

The data, in order of size:

| dataset | n | detail |
|---|---|---|
| EPA PFAS library, concentration-response | **182 unique PFAS** (185 chemicals) | medium-throughput developmental vertebrate assay; 56 of 185 (30%) caused developmental toxicity; benchmark concentrations (BMC) reported; DTXSID per chemical linking to CompTox |
| EPA PFAS library (Truong et al. 2022) | **139 PFAS** | 10 nominal concentrations 0.015–100 µM, 6–120 hpf; 31 induced morphological effects (edema, craniofacial malformation, bent axis, mortality); library was 59% volatile PFAS |
| Rericha et al. behaviour screen | **58 individual PFAS** + 2 mixtures | 14 structural head-group classes; embryonic photomotor response and larval behaviour; described as the most structurally diverse in vivo PFAS bioactivity study to date; 10 PFCAs across a concentration range |
| Transcriptomics follow-up | 13–15 most bioactive PFAS | differential gene expression; useful for mechanism, too small for modelling |

Sources:
- Using Zebrafish to Screen Developmental Toxicity of PFAS —
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC11281043/` (182 unique PFAS)
- Systematic developmental toxicity assessment of a structurally diverse
  library of PFAS in zebrafish, *J. Hazard. Mater.* 431 (2022) 128615 —
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC8970529`
- Rericha et al. 58-PFAS behaviour screen —
  `https://downloads.regulations.gov/EPA-HQ-OPPT-2023-0538-0400/content.pdf`
- Diverse PFAS produce unique transcriptomic changes —
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC11298493/`

**Why it beats LD50 structurally:** every compound is a PFAS, drawn from the
EPA PFAS library, spanning 14 head-group classes and a real chain-length
range. No dilution by trifluoromethyl pharmaceuticals. 182 compounds is
modest, so **count structural clusters before committing** — the detection
floor scales as 1/sqrt(clusters), and 182 PFAS from homologous series may
collapse to 40–60 independent groups.

**Caution:** the endpoint is partly binary (toxic / not toxic, 30% hit rate).
Benchmark concentrations give a continuous target for the actives, but the
analysis may need to be classification plus regression-on-actives, which
changes the power calculation. Work that out before running.

---

## 8.2 Application properties

### Surfactant CMC and surface tension — SurfPro
Covered in section 4 above. 1,503 surfactants, 1,359 pCMC, 50 fluorinated of
which 46 at perfluoro chain ≥ 4. `https://github.com/BigChemistry-RobotLab/SurfPro`

### Fluorine-free firefighting foam — the canonical replacement problem
*Database of Surfactant Structure and Properties to Aid in the Development of
Fluorine-Free, Fire-Suppressing Surfactants and Foams*, ACS Omega 2025,
10(37), 42270–42281, DOI `10.1021/acsomega.5c01726`. Supporting Information
free at `https://pubs.acs.org/doi/10.1021/acsomega.5c01726`.

- **71 surfactant molecular structures** (with SMILES) and **195 surfactant
  mixture formulations**
- Measured interfacial properties; foam properties; foam–fuel interaction
  metrics; **gasoline and heptane fire suppression metrics**
- 126 entries with surface tension vs concentration; CMC for 130 materials
- Naval Research Laboratory data; proprietary surfactants and compositions with
  non-surfactant additives removed
- Built explicitly to support machine learning models

The endpoint is actual fire suppression, not a proxy. This is the replacement
question in its purest form: can a fluorine-free formulation match AFFF?

Two caveats. NRL has concentrated on **silicone-containing** surfactants, so
most entries are fluorine-free and Nate's PFAS-trained models will be out of
domain on them — the same anti-correlation as LD50, in mirror image. And the
field is moving: *An Active Learning Framework for PFAS-Free Surfactant
Discovery in Firefighting Foams*, ACS Omega 2025, 11(40), 61846, appeared
about six weeks ago.

The physics still argues for Nate. Strongly oleophobic fluorosurfactants show
low fuel solubility and increased fuel repulsion; fluorinated foam films are
more stable than fluorine-free films against an oil drop, and fluorine-free
foams extinguish worse. That performance gap is a partition story.

### Air–water interfacial adsorption — logKaw, and regulators use it
Brusseau's compilations. Interfacial adsorption coefficients are derived from
surface-tension data, so this is the same measurement family as SurfPro.

- Brusseau 2019 QSPR: **42 individual PFAS** — homologous series of
  perfluorocarboxylates and perfluorosulfonates, branched perfluoroalkyls,
  polyfluoroalkyls, alcohol PFAS, nonionic PFAS
- *The influence of molecular structure on PFAS adsorption at air-water
  interfaces in electrolyte solutions*, Chemosphere 281 (2021) 130829, DOI
  `10.1016/j.chemosphere.2021.130829` — largest compilation of interfacial
  adsorption coefficients at environmentally representative ionic strengths
- *QSPR-based prediction of air-water interfacial adsorption coefficients for
  nonionic PFAS with large headgroups*, Chemosphere 2023, DOI
  `10.1016/j.chemosphere.2023.140216` — a 1-descriptor model overpredicts
  log K_aw for large-headgroup PFAS; a **2-descriptor model succeeds**
- *Quantifying the adsorption of PFAS and hydrocarbon surfactants at the
  air–water interface: a systematic review and meta-analysis*, Water Research
  284 (2025) 123952, DOI `10.1016/j.watres.2025.123952` — compiles AWIA for
  **both PFAS and hydrocarbon surfactants**

The 2023 result is a direct opening: if a second descriptor is needed, that is
the slot a DFT-grounded logKaw fills. Application relevance is concrete — these
coefficients govern PFAS distribution between soil and porewater, and the EPA
dilution-attenuation soil screening model was revised to account for air-water
interfacial adsorption.

### Fluorinated battery electrolytes — where the property IS the answer
The largest data of anything surveyed, and a *desirable* use of fluorine.

- **24,432 electrolyte molecules** in the JCESR Molecules database, with RDKit
  and Mordred descriptors already generated (*Design principles of fluoroether
  solvents…*, DOI `10.1016/j.jechem.2024.10.015`)
- A **~10,000-solvent** high-throughput DFT dataset relating HOMO–LUMO gap,
  dielectric constant and dipole to performance (Nano Lett. 2025, DOI
  `10.1021/acs.nanolett.5c00797`)
- **~1,000 fluorinated ether solvents** explored by combined DFT, MD, COSMO-RS
  and ML; fluorination degree, steric effects on ether oxygen, and fluorine
  proximity to ether oxygen dictate oxidation reactions
- "Electrolytomics" assembled the largest experimental liquid-electrolyte
  ionic conductivity dataset and identified **97 fluorinated molecules**;
  fluorination leads to high oxidative stability
- A 2025 gradient-boosting model predicts electrolyte oxidation potential with
  **MAE below 0.36 V** (DOI `10.1002/advs.202508814` region; see
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC13480788/`)

**The reframe this forces.** For electrolytes, oxidation potential is not a
feature feeding a downstream model — it *is* the screening criterion. "Does
this fluorinated solvent survive 4.5 V" is an oxidation potential question.
Linear sweep voltammetry distinguishes one fluorinated solvent oxidising at
4.5 V from a close analogue at 4.25 V, and that 0.25 V decides usability.

Nate's oxidation model reports holdout MAE 0.233 V. **Not directly comparable**
— the published 0.36 V is for whole electrolyte recipes, his is single
molecules — but close enough that benchmarking his model on their molecules is
worth doing, and a favourable result is publishable on its own. His reduction
potential model governs the anode side (SEI formation), so both of his
weakest-looking models have a job here.

This path needs no downstream endpoint, no label scarcity, no detection floor.
It needs his model validated against experimental values in that domain. It
may be the fastest route to something useful.

---

## 8.3 Toxicity and hazard endpoints beyond LD50

### EPA PFAS thyroid in-vitro screen
**165 PFAS samples**, nine assays, seven thyroid hormone system targets.
Single-concentration screen, then concentration-response for anything ≥50%
active. Every compound is a PFAS.
- Data: `https://pasteur.epa.gov/uploads/10.23719/1528672/Degitz_Thyroid_PFAS%20screening_230203.xlsx`
- Catalogue: `https://catalog.data.gov/dataset/pfas-in-vitro-data-set`
- Degitz et al., *Toxicology in Vitro* 95:105762 (2024), DOI `10.1016/j.tiv.2023.105762`

### ToxCast / Tox21 PFAS bioactivity
- **150 testing samples / 142 unique parent structures** screened in two
  multiplexed transcription-factor activation bioassays, selected from a
  library of **430 PFAS** (Toxicology 2021, `S0300483X21001128`)
- EPA established a prioritised library of **74 PFAS** for toxicity research
- **hNIS (sodium iodide symporter) inhibition** screening of the ToxCast PFAS
  library — public on data.gov with an xlsx download
- Affinity-selection MS protein target mapping: 1,114 compounds including 446
  ToxCast and 35–74 PFAS; **legacy PFAS bound FABP1 selectively while
  alternative PFAS interacted with all seven FABP isoforms** — a
  structure-driven distinction worth modelling
  (`https://www.biorxiv.org/content/10.1101/2025.03.20.644436.full.pdf`)

### Toxicokinetics — mechanistically ideal, far too small
- Serum half-life: **only 11 PFAS** with measured in vivo serum t½ across 4
  species (human, monkey, rat, mouse); 50 distinct measures by species and sex.
  *Toxics* 11(2):98 (2023), DOI `10.3390/toxics11020098`. Its Supplemental
  Information 3 carries descriptors and **predictions** for 4,136 PFAS across
  eight species — predictions, not labels, so not usable as training targets.
- Serum albumin binding: **8 PFAS** from five structural classes, cross-species
  (human, rat, cow, pig) by differential scanning fluorimetry. *Tox. Sci.*
  199(1):132 (2024)
- Plasma protein binding (unbound fraction): **14 PFAS** across human, rat,
  mouse. *Toxics* 12(4):253, DOI `10.3390/toxics12040253`
- One study investigated toxicokinetics for **54 legacy and emerging PFAS**
  (in vitro hepatic clearance and plasma protein binding) — worth chasing for
  the actual table

Half-life is the ideal target mechanistically — it is driven by protein binding
and lipophilicity, which is Nate's logKow territory — but 8 to 14 compounds
cannot support a feature-contribution test. Treat as validation anecdotes, not
an endpoint.

### Ecotoxicity QSAR literature (context, not data)
Several 2026 papers build PFAS ecotoxicity QSARs on small sets — one on
**26 PFAS** across fish, Daphnid and green algae using quantum chemical
descriptors, reporting R² > 0.9. That R² on 26 compounds is what an
overfit looks like, and it is the kind of claim Nate's rigorous protocol can
act as a counterweight to.

---

## 8.4 Degradation and destruction

### Reductive defluorination — mechanistically perfect, data-poor
- *Interpretation of Reductive PFAS Defluorination with Quantum Chemical
  Parameters* — electron-transfer-limiting mechanism established from
  experimental and theoretical evaluation of **41 structures** in UV/sulfite
- Sulfite generates hydrated electrons (E° = −2.9 V), cleaving C–F and
  achieving >85% defluorination across diverse PFAS including short chains
- Standard metric: the **F index** = fluoride produced / PFAS degraded
- A critical review of UV-advanced reduction processes reports that BDEs of
  PFAS structures show strong relationships with the rate and extent of
  defluorination (ACS Environ. Au, DOI `10.1021/acsenvironau.1c00042`)
- Enhanced PFCA defluorination at pH 12 (ES&T Letters, DOI
  `10.1021/acs.estlett.0c00236`); integrated oxidation + reduction reaching
  near-quantitative defluorination (ES&T 55(10):7052)

**This is where BDE and reduction potential are the governing physics** — an
electron-transfer step set by reduction potential, cleaving a bond set by BDE.
But n is ~41 structures, scattered across papers, which gives perhaps a dozen
independent clusters. Any feature-contribution test would be hopelessly
underpowered.

**So do not frame this as a QSAR.** Frame it as design: nobody else can
predict which specific C–F cleaves first across thousands of candidate
replacements, and Nate's per-bond model does that at 91.7% out-of-sample
accuracy. A group has already applied a VAE-ANN generative framework to find
descriptors governing complete defluorination, explicitly to design rapidly
degradable substitutes — so the idea is live and Nate's per-bond resolution is
the differentiator rather than the concept.

### Other destruction routes worth pulling
Hydrothermal alkaline treatment (PFOS defluorination extent vs NaOH
concentration and temperature, from the patent literature and associated
papers); electrochemical/anodic oxidation rate constants, where oxidation
potential is the governing quantity; sonochemical and plasma. A 2021 ML
framework predicted first-order PFAS degradation rate constants across
electrochemical, photochemical and sonochemical processes — worth finding its
compiled dataset, which may be the largest degradation-kinetics table
available.

### Treatment and sorption — not yet surveyed in depth
GAC and ion-exchange capacity, Koc, soil-water partitioning, membrane
rejection. logKow is the governing quantity. **Open gap: do this next.**

---

## 8.5 Ranked recommendations

1. **Zebrafish developmental toxicity, 182 unique PFAS.** Best combination of
   PFAS-specific chemistry, real structural range, in vivo relevance and a
   published hook pointing directly at logKaw. Check cluster count and settle
   the binary-vs-continuous question first.

2. **Benchmark the oxidation potential model on fluorinated electrolyte data.**
   No downstream endpoint needed, large chemical space, and the property is
   itself the screening criterion. Fastest path to a defensible result.

3. **Surfactant CMC (SurfPro).** Application side, partition physics,
   fluorinated and hydrocarbon on one scale. Gate on domain coverage first.

4. **Air–water interfacial adsorption (Brusseau).** Small but regulator-facing,
   and there is an explicit need for a second descriptor.

5. **EPA thyroid screen, 165 PFAS.** All-PFAS, concentration-response, but
   count clusters.

6. **Fire-suppressing foam database.** Most on-mission endpoint of all, but
   mostly fluorine-free so Nate's models will be out of domain.

7. **Defluorination.** Not as a QSAR. As a design tool built on per-bond BDE.

**Open gaps nobody has covered yet:** sorption and treatability; coatings,
contact angle and oleophobicity; fluorinated refrigerants and atmospheric
lifetime; textile and food-packaging migration. These remain to be surveyed.

---

## 8.6 The pattern across all of it

Three recurring facts, worth holding onto whichever endpoint is chosen.

**Fact one.** PFAS-specific label sets are small — 41, 58, 139, 165, 182, 472.
Detection floors scale as 1/sqrt(independent clusters), so **count clusters
before committing to any endpoint**, and expect homologous series to collapse
hard.

**Fact two.** The anti-correlation keeps recurring in both directions. On
toxicity endpoints the labels sit on lightly fluorinated molecules where his
PFAS-trained models extrapolate. On replacement endpoints like fluorine-free
foams the compounds are fluorine-free, so again out of domain. **Always report
domain coverage alongside performance.**

**Fact three.** For several applications the property model is the deliverable,
not a feature. Electrolyte oxidative stability. Weakest-C–F for designed
degradability. Volatility for environmental partitioning. Those paths bypass
label scarcity entirely, because they need validation rather than a downstream
model. That may be the most valuable realisation in this document.

---

# 9. Two more categories, and the pattern that ties them together

## 9.1 Sorption and treatability — the largest PFAS label set found

**PFASorptionML**, *Modeling PFAS Sorption in Soils Using Machine Learning*,
ES&T 2025, DOI `10.1021/acs.est.4c13284`

- **1,274 K_d entries** for PFAS in soils and sediments
- Includes trifluoroacetate, cationic and zwitterionic PFAS, and neutral
  fluorotelomer alcohols — genuinely broad structural coverage
- PFAS inputs used: molecular weight, **hydrophobicity**, pKa
- Soil inputs: pH, texture, organic carbon content, cation exchange capacity
- Reported importance: **molecular weight, hydrophobicity and organic carbon
  dominate**, while charge density and mineral fraction matter comparatively
  less
- The authors note K_aw should also be considered, since air–water interfacial
  retention matters

Supporting datasets:
- *Predicting the Sorption Capacity of PFAS in Soils: Meta-Analysis and ML*,
  ES&T 2025, DOI `10.1021/acs.est.4c11313` — **44 PFAS across 405 soils from
  35 literature reports**
- *Modelling the sorption behaviour of PFCAs and PFSAs in soils*, Sci. Total
  Environ. 2022 — **435 K_d entries**, with K_OC and K_MIN normalised
  coefficients; sorption on both organic and mineral fractions increases with
  chain length
- Activated carbon: **18 PFAS, 255 batch sorption entries** across granular,
  powdered and colloidal AC with metadata on AC properties and solution
  chemistry; log K* for perfluoroalkyl acids ranged 1.27–2.43
- GAC adsorption of perfluoroalkyl acids from ground and surface water — as
  perfluoroalkyl chain length increases, hydrophobicity increases and affinity
  for the activated carbon surface increases

**Why this is a strong candidate.** Note the count carefully: 1,274 *entries*
are PFAS × soil combinations, so unique compounds number perhaps 44–60. That
still makes it the largest PFAS-specific observation set surveyed, and the soil
covariates give real within-compound replication, which helps the paired
statistics considerably.

Application relevance is direct: K_d drives contaminant transport modelling,
remediation design and soil screening levels. And the treatment-side version
(GAC, ion exchange) answers "can we actually remove this replacement if it
escapes" — a question a screening platform ought to answer.

## 9.2 Analytical identification — the category I missed entirely

You cannot regulate what you cannot detect, and non-target PFAS identification
is a live bottleneck. Two predictable quantities:

**Retention time (RT)** on reverse-phase LC *is* a hydrophobicity measurement.
logKow is the governing physics, not a correlate.

**Collision cross section (CCS)** from ion mobility is a gas-phase size and
shape measurement, and Nate already has DFT geometries for thousands of PFAS.

What exists:
- **FluoroMatch IM**, ES&T 2025, DOI `10.1021/acs.est.4c13846` — open-source
  PFAS ion-mobility analysis software with a **database of 194 PFAS ions**,
  CCS matching, formula prediction, homologous series detection, mass defect
  filtering; expandable by the community
- Each homolog with an additional CF2 **steadily increases in both RT and
  CCS** — a clean monotone homologous-series relationship, which is exactly
  the structure a partition-based descriptor should capture
- CCS prediction from molecular fingerprints by ML is established
  (`https://pmc.ncbi.nlm.nih.gov/articles/PMC9572128/`)
- General RT/CCS prediction models trained on 827 RTs and 357 CCS values
  (pharmaceuticals, not PFAS) — the method is proven, the PFAS-specific
  application is open
- Suspect-screening libraries with measured and predicted RT/CCS for 562
  target and 849 suspect compounds, and a separate library for 1,590
  halogenated organics
- Wellington PFAC30PAR mixture: CCS values measured for 30 PFAS standards
- IMS is reported to help particularly for **short-chain** detection

**The decisive advantage: label noise is low.** CCS is unaffected by matrix or
chromatography, with reproducibility quoted around 3–6% for travelling-wave
instruments and RT prediction accuracy around ±1–3 min. Compare that with rat
oral LD50's irreducible MAE of 0.243 log units. **This is the first endpoint
surveyed where the label floor is not the binding constraint.** A small feature
improvement is actually detectable here.

**Caveat:** 194 PFAS ions in the FluoroMatch database, and homologous series
will collapse to few clusters. But with low label noise and a monotone
structure-property relationship, the signal-to-floor ratio is far better than
anywhere else.

---

## 9.3 The pattern — three endpoints where the literature already named Nate's property and used a proxy

This is the most actionable thing in this document.

| endpoint | what the published work found | the proxy they used | Nate's version |
|---|---|---|---|
| zebrafish developmental toxicity, 182 PFAS | **volatility** was the only one of six physicochemical parameters associated with toxicity (p < 0.01) | a volatility classification / decision tree | DFT logKaw |
| soil sorption K_d, 1,274 entries | **hydrophobicity** among the top-importance inputs alongside MW and organic carbon | a generic hydrophobicity descriptor | DFT logKow |
| air–water interfacial adsorption, 42 PFAS | a 1-descriptor QSPR **overpredicts** log K_aw for large-headgroup PFAS; a **2-descriptor** model succeeds | one bulk descriptor | DFT logKaw as the second descriptor |

In all three cases the field has already established that one of Nate's exact
properties drives the endpoint, and has used a cheap proxy for it. That makes
the experiment a **direct substitution test** rather than an open-ended feature
hunt:

> Swap their proxy for his DFT-grounded version, in the same role, same column
> count. No dilution confound. Measure the paired difference.

A substitution test is the cleanest design available, and it is the one Nate's
work is best positioned to win — because a DFT-computed partition coefficient
should beat an additive atom-contribution estimate specifically on fluorinated
chains, where the additive schemes are known to fail.

---

## 9.4 Revised ranking

1. **Soil sorption K_d (PFASorptionML, 1,274 entries).** Largest label set,
   hydrophobicity already named as a top driver, direct substitution test,
   soil covariates give within-compound replication. Best n-to-mechanism ratio
   of anything surveyed.
2. **Zebrafish developmental toxicity (182 unique PFAS).** All-PFAS, in vivo,
   and volatility is the single published physicochemical hook.
3. **Analytical RT/CCS (194 PFAS ions).** Lowest label noise of any endpoint,
   monotone relationship, logKow is the governing physics for RT. Smallest n,
   but the best floor.
4. **Benchmark oxidation potential on fluorinated electrolytes.** No downstream
   model needed; property is itself the criterion.
5. **Surfactant CMC (SurfPro, 1,359 pCMC, 50 fluorinated).** Application side,
   partition physics, shared scale with hydrocarbons.
6. **Air–water interfacial adsorption (42 PFAS).** Small, regulator-facing,
   explicit need for a second descriptor.
7. **EPA thyroid screen (165 PFAS).** All-PFAS concentration-response.
8. **Fire-suppressing foam (71 structures).** Most on-mission, but mostly
   fluorine-free so his models are out of domain.
9. **Defluorination (~41 structures).** As a design tool on per-bond BDE, not
   as a QSAR.

**Still unsurveyed:** coatings, contact angle and oleophobicity; fluorinated
refrigerants and atmospheric lifetime / GWP; food-packaging migration;
membrane rejection; biodegradation and enzymatic defluorination; fluorine in
pharmaceuticals and agrochemicals (by data volume the largest fluorine
application of all, via ChEMBL, and the lightly-fluorinated space where his
domain coverage is currently weakest).

---

# 10. CORRECTIONS — an independent audit refuted the main result

An independent agent re-ran everything from scratch and audited the method.
Its full write-up is `audit/AGENT_REVIEW.md`; new scripts are in `audit/`
(`A1_dupes_and_clusters.py`, `A2_fingerprint_control.py`,
`A3_surfpro_count.py`). It modified nothing existing.

**Read this section before acting on sections 3, 4 or 9.**

## 10.1 What survived

- **Fully reproducible.** A from-scratch re-run matched
  `reports/07_contrasts.txt` to four decimals on every set.
- `MDE = 2.8 × SE` is correct: 1.960 + 0.8416 = 2.8016, 80% power at
  two-sided α = 0.05.
- The cluster bootstrap in `07_contrasts.py` is implemented correctly — the
  size-weighted ratio estimator agrees with `delta.mean()`, and clusters are
  the right resampling unit. (`flat`/`offs` are dead code.)
- The paired difference of absolute errors is the right statistic.
- The step-6 → step-7 dilution correction was a genuine catch, and permuting
  the six-column block as a unit (preserving their joint distribution) was the
  right choice.
- The BDE audit (step 2) is the strongest work in the folder.
- The label-noise derivation is right: 0.322 × √(2/π) = 0.257 single-record,
  0.243 replicate-weighted.
- The `predict.py` `model_dir` bug is real. Fix it.

## 10.2 The missing control — my design could not tell DFT physics from laundered fingerprint

The six "DFT features" are **predictions from Morgan fingerprints plus RDKit
descriptors**. My baseline was **descriptors only, with no fingerprint**. So
any gain over it could be DFT physics *or* fingerprint information passed
through a regression — and **the shuffled null cannot distinguish the two,
because shuffling destroys both.**

`treat − null` answers "does this block carry any information?", not "does it
carry *DFT* information?". Sections 3 and 9 read it as the latter. That was
wrong.

The audit added the missing arm: six PCA components of the same Morgan
fingerprint (`fpc6`), and a new set **E = D ∩ fluorinated**.

| set | n | clus | %F | base | +DFT | +shuf | +fpc6 | treat−null | treat−fpc6 | treat−base |
|---|---|---|---|---|---|---|---|---|---|---|
| B_fluorinated | 842 | 345 | 100 | .5693 | .5744 | .5666 | .5692 | **+0.0077** | +0.0052 | +0.0051 |
| C_indomain_all6 | 221 | 75 | 100 | .4973 | .5026 | .5049 | .4971 | −0.0023 | +0.0055 | +0.0053 |
| D_indomain_part | 628 | 224 | **60** | .4264 | .4215 | .4323 | .4300 | **−0.0109** | **−0.0086** | −0.0049 |
| **E = D ∩ F** | **377** | **133** | **100** | .4787 | .4874 | .4910 | .4839 | **−0.0036** | **+0.0036** | **+0.0087** |

## 10.3 The refutation

On set D the signal **survived** the tougher fingerprint control:
`treat − fpc6` = −0.0086, CI [−0.0161, −0.0010], P 0.987. Credit where due.

**But set D is 40% non-fluorinated.** 251 of its 628 molecules contain no
fluorine at all. The arithmetic was already sitting in my own
`reports/09_strata.txt` — 2.0% of 12,486 no-F molecules ≈ 250, plus 377
fluorinated ≈ 628 — and I never did it.

Restrict to the fluorinated molecules (set E) and:

- the effect drops **threefold** to −0.0036 (P 0.732 — no signal)
- `treat − fpc6` **flips sign** to +0.0036: the DFT features now do *worse*
  than six fingerprint principal components
- the only deployable contrast, `treat − baseline`, becomes **+0.0087, CI
  [+0.0001, +0.0167] — significantly worse than baseline**

Set B (842 fluorinated, *more* clusters than D) agrees at +0.0077. Set E's
floor is wider (MDE 0.0169 vs 0.0108) so some lost significance is power — but
power does not explain a threefold drop in the point estimate *and* a sign flip.

> **There is no measured evidence that these six features help on fluorinated
> molecules, on any set, by any contrast.**

So section 9's conclusion 1 — "the set D signal stands, and I under-sold it …
it sits squarely in the replacement-like space" — is **false**. The signal sits
substantially in non-fluorinated chemistry.

The domain-gating story fails too: set C is the strictest domain filter *and*
100% fluorinated, so if gating were the mechanism it should show the largest
effect. It shows −0.0023, P 0.627, `treat − fpc6` +0.0055.

## 10.4 Other defects found

1. **The null arm is a single permutation.** The whole detection floor rests on
   one draw, and the cluster bootstrap does not capture that variance. Proof it
   matters: the "dilution cost" came out +0.0032 / **−0.0026** / +0.0076 /
   +0.0059 across sets — a cost of carrying six extra columns **cannot be
   negative**. So "bolting six columns on costs +0.003 to +0.008" over-reads
   four noisy draws. **Fix: average the null over ≥10 permutations.**
2. **`P` is not a p-value.** `p_help = (b < 0).mean()` is bootstrap mass below
   zero, roughly one minus a one-sided p-value. I quoted "P = 0.998" as though
   it were a p-value. Rename it `P(beats shuffled)`.
3. **No multiplicity correction.** Four nested sets × three contrasts = twelve
   looks, and the one "signal" cleared its own floor by 1% (−0.0109 vs MDE
   0.0108). Textbook winner's curse — and set E fails to replicate it.
4. **Sphere-exclusion clustering is non-transitive**, so it does not do what the
   notebook claims. Measured max Tanimoto to a molecule in a *different*
   cluster: ≥0.9 for 1.2%, ≥0.8 for 3.3%, ≥0.7 for 9.8%, ≥0.6 for 24.2%;
   **median max cross-cluster Tanimoto 0.475 — above the 0.35 cutoff that
   defines a cluster.** Consequences: absolute MAEs are optimistic, so
   comparing "baseline 0.4504" against published 0.45–0.60 flatters this work;
   and **3,577 clusters overstates the independent units, so every SE and every
   MDE is too small** — including the 1/√clusters scaling in section 9. The
   paired contrast is largely immune. Also, a domain threshold and a cluster
   threshold answer different questions; reusing 0.35 for both was unjustified.
5. **Duplicate molecules never checked.** Dedup was canonical-SMILES only.
   Measured: 1,132 redundant rows by InChIKey skeleton, 1,092 by
   desalted/neutralised/flat SMILES, 1,351 by tautomer skeleton — about **8%
   of the matrix**. Impact is small (0 salts, and of 980 flat-duplicate groups
   only 12 split across clusters, within-group label spread median 0.000) but
   58 duplicate groups contain a fluorinated molecule.
6. **Headroom arithmetic mixed reference points.** "6% of achievable
   improvement" used the null-referenced −0.0109 against baseline-referenced
   headroom 0.1834. The baseline-referenced effect is −0.0049, so **2.7% with a
   CI straddling zero** — and +0.0087 on set E.
7. **Step 6's leak test was circular** — it tested the null arm against its own
   SE.
8. **Inference is conditional on one fold assignment.** `GroupKFold` has no
   shuffle; the five seeds vary only XGBoost's subsampling. Defensible, but say so.
9. **The label floor is transplanted across datasets.** 0.322 comes from
   `Acute_Oral_Toxicity.xlsx` (CASRN-keyed); the labels come from
   `ldtoxdb-classified.csv` (SMILES-keyed). The unit shift transfers fine but
   the curation match is unverified. Add selection bias (only 902 of 6,775
   chemicals carry repeats, and they were re-measured *because* someone doubted
   the number), censoring truncation, and CASRN grouping splitting
   hydrates/salts. **Call it 0.25 ± 0.03.** Also
   `labels/ld50_rat_oral_aggregated.csv` is never used downstream.
10. **The anti-correlation claim is partly wrong.** The *rate* trend is real and
    monotone. But n is not monotone (262 at 1 F, **424** at 2–3 F), and the
    decisive quantity — in-domain *labelled* molecules — **peaks in the
    middle**: ≈46 at 1 F, **≈234 at 2–3 F**, ≈61 at 4–6 F, ≈19 at 7–12 F, 17 at
    13+ F. So "where your models are in domain there is almost no data" is
    false across the middle of the range. The real constraint is simpler: the
    fluorinated labelled set is **842 molecules / 345 clusters** total, and the
    legacy end is **24 / 9**. Calling that sentence "the single most useful
    sentence in this folder" overreached.
11. **"Extends the domain to cover 82% of single-F molecules"** is just
    100 − 17.6, the size of the current gap, presented as a projected gain.
12. `05_build_matrix.py`'s AD-score line silently switches between the
    partition and property query builders, and `one` is read from whichever
    earlier loop iteration last set it. It works, but the domain flags defining
    sets C/D/E hang off it. **Add an assert.**

## 10.5 Fix before anything else runs

- ≥10 permutations for the null arm
- Make `fpc6` (or the raw fingerprint in the baseline) a **standing control**
- Redefine clusters on their own merits, verify with `audit/A1`'s
  cross-cluster check, then **re-derive every MDE**
- Dedup on InChIKey skeleton
- **Pre-register one evaluation set** (fluorinated, in-domain) instead of
  reading four nested sets and quoting whichever clears its floor
- Rename `P`
- Rewrite section 9's conclusion 1

## 10.6 The reframe that matters most — effect size, not sample size

Calibrated on this folder's own numbers, MDE as a percentage of baseline MAE
against cluster count K:

```
(3577, 0.4%)  (345, 2.6%)  (224, 2.5%)  (75, 5.3%)   ->   MDE% ~= 45/sqrt(K)
K=34  -> 7.7%     K=50 -> 6.4%     K=100 -> 4.5%     K=200 -> 3.2%
```

**This reverses the assumption driving sections 4, 8 and 9.** I had been
hunting for bigger n. But on LD50 the *expected* effect was 1–6% of baseline
MAE, which sits on top of the floor at any realistic K. On an endpoint where a
DFT quantity is **rate-determining**, the expected effect is 30–60% — and at
that effect size **30–50 structures suffice.**

What this project needs is a bigger effect, not more labels.

Corollary: for every PFAS endpoint the independent unit is **the compound, not
the measurement**. Datasets that look large shrink hard — the soil sorption set
I called "1,274 entries" in section 9.1 is **1,227 records over 47 compounds**.

## 10.7 Corrected endpoint ranking

**1. Reductive defluorination by hydrated electrons (UV/sulfite), deF%.**
The only endpoint where Nate's *strongest* asset is the *governing* quantity:
dissociative electron transfer cleaves the weakest C–F bond, which his model
names correctly 91.7% of the time, and reduction potential supplies the
electron-attachment term. deF% spans ~0–100%, so expected effect 30–60% against
a floor of 8–10% even at K ≈ 15–20. Headgroup and chain length alone cannot
reproduce the within-class ordering (FTCAs degrade only for n ≥ 5; PFSAs differ
from PFCAs at equal n) — exactly what a per-bond BDE vector should explain.
- **Bentel et al., ES&T 2019: 34 PFAS**, deF% at 48 h *with standard
  deviations* in Table 1. PFCAs n=1–10, FTCAs n=1–8, PFdiCAs n=1–10, PFSAs
  n=1–4,6,8. DFT C–F BDEs computed at B3LYP-D3(BJ)/6-311+G(2d,2p)/SMD for
  every structure. Full text `https://www.enviro.wiki/images/f/f5/BentelEtAl2019.pdf`
- **Ho (UNSW) 2025 supplementary deposit — most reusable found:** DOI
  `https://doi.org/10.26190/unsworks/31135`, **CC BY 4.0**, optimised XYZ
  geometries + descriptor CSVs + BDE values. An independent openly-licensed
  PFAS C–F BDE set to test transferability on *before* touching experimental
  labels.
- **Raza/Wong ChemRxiv 2019**, DOI `10.26434/chemrxiv.9756557.v1`: 564 computed
  C–F BDEs, best FFNN MAD 0.70 kcal/mol, R² 0.93. Nate's 1.065 kcal/mol over
  10,444 BDEs / 545 parents is a favourable comparison worth making in print.
- Use Table 1's own SDs to set the label floor rather than transplanting one.

**2. Human serum albumin binding, K_a.** **65 PFAS congeners across 20
chemical classes** (+3 fatty-acid controls) by differential scanning
fluorimetry; K_a 0.03–4.17 mM⁻¹, ΔT_m 1.10–20.6 °C, 46/65 bound. *Toxicol.
Sci.* 203(1) 67, open access CC BY-NC, Tables S1–S7. Classes are **diverse,
not homologous**, so effective K ≈ 40–55 → floor 6–7%. **The replacement end
is represented** — fluorotelomer alcohols, acrylates/methacrylates,
polyfluoroalkyl tetrols, hydrofluoroolefins, trifluoromethanesulfonates.
Mechanism: hydrophobic pocket = logKow, headgroup/Arg-Lys interaction =
dipole; BDE irrelevant, say so. **Published baseline to beat** (SVR R² 0.854;
LogReg AUROC 0.936) — which removes the "what do I compare against" problem.
Also check hTTR binding affinities, Zenodo DOI `10.5281/zenodo.17279729`,
CC BY 4.0 — compound count not stated, one download to find out. Far better
than the ToxCast TTR screen, which has 1,512 chemicals but only ~12 PFAS with
an EC50.

**3. SurfPro CMC.** Counts confirmed independently: 1,503 records, 51 with
fluorine, 50 OECD PFAS, 47 at perfluoro chain ≥ 4. Property coverage
(all / fluorinated): pCMC 1,359 / 50; AW_ST_CMC 932 / 18; Γmax 700 / 18.
**License is CC BY-NC-SA 4.0 — note the NC clause if the platform ever goes
commercial.** Mechanism is the cleanest of his non-BDE features anywhere:
ΔG_mic ≈ RT·ln(CMC) is tail transfer water→micelle, which is logKow almost by
definition; Γmax and Π_CMC are logKaw; headgroup repulsion is dipole. Gap and
redox are incidental — leave them out. **And it answers section 9 directly:
the labels sit exactly where his models are in domain (13+ F → 100% coverage),
so the anti-correlation is a property of LDToxDB, not of chemistry.**
*Caveat:* SurfPro has essentially **no replacement-end fluorosurfactants** —
one compound each at 1, 2 and 3 fluorines. If anything here justifies new
measurements, it is CMC and surface tension for short-chain candidates.

**4. Air–water interfacial adsorption K_aw.** Water Research 2025 meta-analysis
of 74 studies. **Compound count and data availability unverified** — thirty
minutes of checking decides whether this belongs at #2.

**5. Soil–water Koc.** ES&T 59(15) 7678: **1,227 Kd entries over 47 PFAS and
451 soils**, dataset in `es4c13284_si_002.xlsx`, tool at
`https://hydrogeochem.geo.uni-tuebingen.de/pfas`. Widest chemical coverage
anywhere — PFCA C2–C14, PFSA C4–C10, PFPA C6–C10, PFPiA C12–C16, FOSA C4–C8,
FTOH 4:2–10:2, GenX, ADONA, Cl-PFAES, cationic and zwitterionic. But 47
compounds ≈ 20 effective clusters → floor 8–10%, the soil axis carries most of
the variance, and **the incumbent model already uses logKow**, so the
achievable claim is only "my logKow beats OPERA's".

### Below the line
- **PPARα**: 34 PFAS, BMD endpoint, good modern replacement panel (HFPO-DA,
  ADONA, Nafion BP1/BP2, 8:2 Cl-PFESA), published QSAR R² 0.92. No advantage
  over #1.
- **FABP / affinity-selection MS**: 74-PFAS library, 16 validated K_D
  (0.02–149 µM), code at `https://github.com/huiUofT/EAS-MS`, PDB 9NIU.
  Beautiful chain-length switch but 16–35 points is a hypothesis, not a test.
- **PFAS-coated surface wettability**: 232 unique molecules, 4 head groups ×
  58 structures, C1–C7 including branched — exactly the fluorination range
  nothing else covers, CC BY 4.0. **But the labels are MD-simulated contact
  angles, not measurements.** Useful as a clean substrate for the feature
  question; cannot support a performance claim.
- **ToxCast/Tox21**: most structures (EPAPFASINV list = 430 PFAS; thyroid
  165 samples × 9 assays; sodium-iodide symporter 149 unique PFAS, 38 active
  ≥20%). **Labels are hostile to a feature-effect study** — sparse positives,
  cytotoxicity and interference confounding (301 of 1,813 dropped for
  autofluorescence alone), and no privileged link from a BDE or dipole to
  "fraction of assays fired". Use it to *select compounds*, not as the endpoint.
- **BCF**: 33 PFAS with experimental log BCF, PFBA C4 → PFOcDA C18, CC BY 4.0 —
  but the published MLR already reaches R² 0.924 on four descriptors, so no
  headroom to contest.
- **Serum half-life**: 11 PFAS, 91 data points. Code at
  `https://github.com/USEPA/CompTox-PFASHalfLife`. Below any useful floor.
- **GAC / ion exchange**: no compiled multi-PFAS isotherm dataset with released
  data found; capacity depends as much on the carbon as the molecule.
  Deprioritise.
- **Thermal stability, dielectric properties**: could not confirm that any
  compiled structure-resolved experimental dataset exists. Do not plan around
  them.
- **Microbial/enzymatic defluorination**: single-digit structures per study.
  Not viable today.

### Explicitly unconfirmed — do not plan around these
The ACS Omega fluorine-free fire-suppressing-foam database (section 8.2): I
have search-snippet descriptions of its contents (71 structures, 195
formulations), but the audit could not reach the file by any route. Treat the
counts as reported-but-unverified and check it on a browser that can reach ACS.
Also unverified: Creton PFAS-CMC Table S1 row count (figshare 25567489); the
electrochemical-oxidation ML compilation (paywalled); the air–water
meta-analysis compound count; the Degitz thyroid XLSX contents; the hTTR Zenodo
compound count; SurfPro2's size.
