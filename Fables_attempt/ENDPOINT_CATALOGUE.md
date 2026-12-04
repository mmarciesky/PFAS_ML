# PFAS endpoint catalogue — step 1

Every candidate endpoint for testing Nate's DFT-derived features, with: what
data exists, how much, where, under what licence, what models have already
been built on it (the benchmark to beat), which of his six properties are
mechanistically central, and whether the numbers support a test at all.

**Status column is honest.** `VERIFIED` = I or the audit agent read the counts
from the source. `REPORTED` = counts come from an abstract or search snippet,
file not opened. `UNCONFIRMED` = could not reach it; do not plan around.

**His assets:** per-bond BDE (10,444 DFT values, 545 parents, holdout MAE 1.065
kcal/mol, 91.7% correct on weakest bond out of sample) · logKow (MAE 0.270) ·
logKaw (0.598) · dipole (1.149 D) · HOMO–LUMO gap (0.193 eV) · oxidation
potential (0.233 V) · reduction potential (R² 0.658).

**The feasibility rule**, calibrated on his own LD50 runs:
`MDE% ≈ 45/√K` where K = independent structural clusters.
K=20 → 10% · K=34 → 7.7% · K=50 → 6.4% · K=100 → 4.5% · K=200 → 3.2%.
**So the question is never "is n big enough" alone — it is "is the expected
effect bigger than 45/√K".** An endpoint where a DFT quantity is
rate-determining has an expected effect of 30–60% and needs only 30–50
structures. An endpoint where it is one correlate among many has an expected
effect of 1–6% and is unwinnable at any realistic K.

---

## MASTER TABLE

| # | endpoint | n (compounds) | existing model to beat | his key features | status | verdict |
|---|---|---|---|---|---|---|
| 1 | Reductive defluorination deF% (UV/sulfite) | 34 (Bentel) | quantum-parameter interpretation, 41 structures | **BDE**, E_red | VERIFIED | **test first** |
| 2 | PFAS degradation rate constant k (EO/photo/sono) | ~100s of records; applied to 2,631 | **XGBoost R² 0.568, RMSE 0.448** | **BDE**, E_ox, E_red | REPORTED | **strong — weak benchmark** |
| 3 | Human serum albumin binding K_a | 65 across 20 classes | SVR R² 0.854; LogReg AUROC 0.936 | logKow, dipole | VERIFIED | **strong** |
| 4 | Surfactant CMC / surface tension | 1,503 total; 50 fluorinated | SurfPro GNN multi-property | **logKow**, logKaw, dipole | VERIFIED | strong (application) |
| 5 | Physicochemical properties (direct validation) | **200,000+ records**, PFAS subset smaller | QSPR/OPERA; global beats PFAS-only | **all six are the target** | REPORTED | **his models ARE the deliverable** |
| 6 | Soil–water K_d / K_oc | 47 PFAS, 451 soils, 1,227 records | ML on MW + logKow + charge density | logKow | VERIFIED | moderate — incumbent uses logKow |
| 7 | Air–water interfacial adsorption K_aw | 42 (2019); 74 studies (2025) | 1-descriptor QSPR fails, 2-descriptor works | **logKaw** | REPORTED | moderate — purest logKaw test |
| 8 | Zebrafish developmental toxicity | 182 unique PFAS | volatility decision tree | logKaw | REPORTED | moderate |
| 9 | Electrolyte oxidative stability | 24,432 molecules; 97 fluorinated w/ expt | GBR MAE < 0.36 V | **E_ox**, E_red, gap | REPORTED | **direct deployment** |
| 10 | EPA thyroid in-vitro | 165 PFAS samples × 9 assays | none published as QSAR | unclear | REPORTED | fair |
| 11 | Sodium-iodide symporter inhibition | 149 unique PFAS, 38 active | none | unclear | VERIFIED | fair |
| 12 | PPARα activation | 34 PFAS | QSAR R² 0.92 / 0.84 | logKow | VERIFIED | fair — no edge over #1 |
| 13 | Fire-suppressing foam performance | 71 structures, 195 formulations | AUC-based ML published | logKow, logKaw | REPORTED | on-mission, out of domain |
| 14 | Analytical RT / CCS | 194 PFAS ions | CCS-from-fingerprint ML | **logKow** (RT) | REPORTED | best label noise |
| 15 | FABP binding K_D | 16 validated | none | logKow | VERIFIED | hypothesis only |
| 16 | PFAS-coated surface wettability | 232 molecules, C1–C7 | MD-derived, not experimental | logKaw, dipole | VERIFIED | labels simulated |
| 17 | BCF bioconcentration | 33 PFAS | **MLR R² 0.924 on 4 descriptors** | logKow | VERIFIED | no headroom |
| 18 | Serum half-life | 11 PFAS, 91 points | RF classifier | logKow | VERIFIED | below floor |
| 19 | GAC / ion exchange capacity | no compiled set found | — | logKow | — | deprioritise |
| 20 | Enzymatic / microbial defluorination | single digits per study | — | BDE | — | not viable |
| 21 | Thermal stability, dielectric | **no dataset confirmed to exist** | — | gap, dipole | UNCONFIRMED | do not plan |

---

# FAMILY A — Degradation and destruction (BDE, redox potentials)

## A1. Reductive defluorination by hydrated electrons, deF% — **TEST FIRST**

**Why it is first.** The only endpoint where his *strongest* model is the
*governing physical quantity*. Dissociative electron transfer cleaves the
weakest C–F bond; his model names that bond correctly 91.7% of the time out of
sample. Reduction potential supplies the electron-attachment term. deF% spans
0–100%, so the expected effect is 30–60% against a floor of ~8–10% even at
K ≈ 15–20.

Decisively: headgroup and chain length **alone cannot** reproduce the
within-class ordering — FTCAs only degrade for n ≥ 5, and PFSAs differ from
PFCAs at equal n. That residual ordering is exactly what a per-bond BDE vector
should explain and a 2D descriptor cannot.

**Data**
- **Bentel et al., ES&T 2019 — 34 PFAS, deF% at 48 h with standard deviations
  in Table 1.** PFCAs n=1–10, FTCAs n=1–8, PFdiCAs n=1–10, PFSAs n=1–4,6,8.
  DFT C–F BDEs computed at B3LYP-D3(BJ)/6-311+G(2d,2p)/SMD for every structure
  — so a published BDE set to cross-check his model against.
  Full text `https://www.enviro.wiki/images/f/f5/BentelEtAl2019.pdf`;
  SI on ACS figshare (collection 4435877 / article 7851419). **VERIFIED**
- **Ho (UNSW) 2025 supplementary deposit** — DOI
  `https://doi.org/10.26190/unsworks/31135`, handle 1959.4/104872, **CC BY
  4.0**: optimised XYZ geometries, descriptor CSVs, BDE values. An independent
  openly-licensed PFAS C–F BDE set to test transferability on *before*
  touching experimental labels. (`ch5_energies.tgz` is ACS-copyright.) **VERIFIED**
- **Raza/Wong ChemRxiv 2019**, DOI `10.26434/chemrxiv.9756557.v1` — 564
  computed C–F BDEs, 414/150 split, best FFNN MAD 0.70 kcal/mol, R² 0.93.
  Labels are computed, not experimental. His 1.065 kcal/mol over 10,444 BDEs /
  545 parents is a favourable comparison worth making in print. **VERIFIED**
- Extensions to roughly 60–120 structures: ES&T Lett. DOI
  `10.1021/acs.estlett.0c00236` (PFCA defluorination at pH 12); ES&T 55(10)
  7052 (integrated oxidation + reduction, near-quantitative defluorination);
  Nat. Commun. `s41467-026-72906-7`. **REPORTED**
- Prior art: *Interpretation of Reductive PFAS Defluorination with Quantum
  Chemical Parameters* — electron-transfer-limiting mechanism from 41
  structures in UV/sulfite. **So quantum descriptors here are not a new idea.**
  His differentiator is per-bond resolution at scale, not the concept.
- A VAE-ANN generative framework has already been applied to find descriptors
  governing complete defluorination, explicitly to design degradable
  substitutes. Competitive landscape is live.

**Standard metric:** F index = fluoride produced / PFAS degraded.
**Label floor:** use Table 1's own standard deviations. Do not transplant a
floor from another dataset — that was a defect in the LD50 work.
**Risk:** homologous series collapse K. Count clusters first.

## A2. PFAS degradation rate constant across EO / photochemical / sonochemical — **STRONG, WEAK BENCHMARK**

This is the best "beat an existing model" opportunity found anywhere.

**The published benchmark is weak and names his property as the driver.**
*Using Machine Learning to Predict First-Order Reaction Rate Constants of PFAS
Degradation*, Bull. Environ. Contam. Toxicol. 2026, 116(2):27, DOI
`10.1007/s00128-025-04179-7`:
- XGBoost best of four algorithms, **test R² = 0.568, RMSE = 0.448** — that is
  a lot of unexplained variance to attack
- Integrates molecular descriptors with experimental conditions
- Applied to predict degradation for **2,631 PFAS from the OECD database**
- Clustering identified structural groups with higher degradation potential,
  **"especially those containing weaker bond energies or labile functional
  groups"** — the authors themselves point at bond energy, using a descriptor
  proxy. His per-bond BDE model is the direct upgrade. **REPORTED**

**Related sets**
- *A machine learning-based framework toward predicting PFAS degradation and
  defluorination in electrochemical oxidation with automated EE/O estimation*
  — 11 input variables identified from a comprehensive review of the PFAS EO
  literature; separate curated datasets for degradation (DG) and
  defluorination (DF). ScienceDirect `S0011916426009446`. **Paywalled —
  compound count and data release UNCONFIRMED.** Worth one browser attempt.
- QSAR for **15 typical chain PFAS** in a boron-doped-diamond electro-oxidation
  system, Chem. Eng. J. 2026, 529, 172874. **REPORTED**
- Far-UVC 222 nm direct photolysis: photolysis rate constants
  k_222nm = 8.19–34.76, up to 81% parent decay for degradable PFAS; includes
  PFBS, PFHxS and short chains.
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC10425954/` **REPORTED**
- Photocatalytic PFOA degradation ML: dataset built on catalyst particle size,
  surface area, TiO2 dosage, pH, light intensity, temperature — **process
  variables dominate, molecular structure is a minor axis.** Poor fit for a
  structure-feature test. **REPORTED**
- Hydrothermal alkaline treatment: PFOS defluorination extent vs NaOH
  concentration and temperature (patent literature + papers). **REPORTED**
- Method precedent: DFT + ML QSAR for heterogeneous peroxymonosulfate
  treatment, ES&T 2023, DOI `10.1021/acs.est.2c09034`.

**Caution:** these datasets mix molecular structure with process conditions
(anode material, current density, pH, catalyst). The process axis may carry
most of the variance, exactly as it does for soil sorption. Check the
variance decomposition before committing.

## A3. Enzymatic / microbial defluorination
Single-digit structures per study. **Not viable today.** Revisit if a
compilation appears.

---

# FAMILY B — Binding and bioactivity (logKow, dipole)

## B1. Human serum albumin binding K_a — **BEST BIOACTIVITY OPTION**

**Data: 65 PFAS congeners across 20 chemical classes** (+3 fatty-acid
controls), differential scanning fluorimetry. K_a 0.03–4.17 mM⁻¹, ΔT_m
1.10–20.6 °C, **46 of 65 bound.** *Toxicol. Sci.* 203(1) 67,
`https://academic.oup.com/toxsci/article/203/1/67/7762113`, **open access CC
BY-NC**, data in Tables S1–S7. **VERIFIED**

**Why it beats the other bioactivity options**
- Classes are **diverse, not homologous**, so effective K ≈ 40–55 → floor
  6–7%. Homologous series are what collapse K elsewhere.
- **The replacement end is represented**: fluorotelomer alcohols, acrylates and
  methacrylates, polyfluoroalkyl tetrols, hydrofluoroolefins,
  trifluoromethanesulfonates, trifluoro-crotonates.
- **A published baseline exists to beat** — SVR R² 0.854, logistic regression
  AUROC 0.936. That removes the "what do I compare against" problem that made
  the LD50 work murky.
- Mechanism is specific: the hydrophobic binding pocket is **logKow**; the
  headgroup interaction with Arg/Lys residues is **dipole**. BDE is irrelevant
  here — say so explicitly rather than throwing all six features in.

**Companions**
- Cross-species albumin binding (human, rat, cow, pig) by DSF: 8 PFAS from
  five structural classes. DOI `10.1093/toxsci/kfae028`. **VERIFIED**
- Plasma unbound fraction across human/rat/mouse: 14 PFAS. *Toxics* 12(4):253,
  DOI `10.3390/toxics12040253`. **VERIFIED**
- **hTTR (transthyretin) binding affinities, Zenodo DOI
  `10.5281/zenodo.17279729`, CC BY 4.0** — one 38 kB XLSX of literature
  values (Evangelista & Papa; paper DOI `10.3390/toxics13070590`). **The page
  does not state n.** Plausibly 50–150 PFAS. One download settles it, and if
  it is >80 compounds it may outrank albumin. **UNCONFIRMED — check this first.**
- Far worse alternative: the ToxCast TTR screen has 1,512 chemicals but **only
  ~12 PFAS with an EC50**. `https://pmc.ncbi.nlm.nih.gov/articles/PMC13617627`

## B2. FABP binding K_D
74-PFAS library, 35 screened against 50 proteins, **16 validated FABP K_D
(0.02–149 µM)**. `https://www.biorxiv.org/content/10.1101/2025.03.20.644436`,
code `https://github.com/huiUofT/EAS-MS`, structure PDB 9NIU. **VERIFIED**

Beautiful chain-length switch — long PFECAs bind all seven FABP isoforms,
short ones bind none; legacy PFAS bind FABP1 selectively. Exactly the
legacy-versus-replacement axis the platform cares about. But 16 points is a
hypothesis, not a test.

## B3. PPARα activation
**34 PFAS**, benchmark-dose endpoint, good modern replacement panel (HFPO-DA,
HFPO-TA, ADONA, Nafion BP1/BP2, 8:2 Cl-PFESA). Published QSAR R² 0.92 / 0.84,
data in Supplementary Material 3.
`https://pmc.ncbi.nlm.nih.gov/articles/PMC13086658/` **VERIFIED**
No advantage over A1 — same n, weaker mechanistic claim for his features.

## B4. ToxCast / Tox21 PFAS screens
Most structures of any family, but the labels fight you.
- EPA chemical lists: **EPAPFASINV = 430 PFAS**
  (`https://comptox.epa.gov/dashboard/chemical_lists/EPAPFASINV`),
  EPAPFASINSOL 43, EPAPFAS75S1 74 unique, EPAPFAS75S2 75; tiered testing of 150
- **Thyroid: 165 PFAS samples × 9 assays**, seven thyroid hormone system
  targets, single-concentration then concentration-response for actives.
  Degitz et al., *Toxicology in Vitro* 95:105762 (2024), DOI
  `10.1016/j.tiv.2023.105762`. EPA ScienceHub DOI `10.23719/1528672`; XLSX
  listed at `https://catalog.data.gov/dataset/pfas-in-vitro-data-set`.
  **URL confirmed as listed; file contents UNCONFIRMED** (both the audit agent
  and I were blocked from downloading).
- **Sodium-iodide symporter: 149 unique PFAS, 38 active at ≥20%, 25 at ≥50%.**
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC12050117/` **VERIFIED**
- 150 samples / 142 unique parents in multiplexed transcription-factor assays,
  from a 430-PFAS library. **REPORTED**
- 147 PFAS in BioMAP phenotypic screening
- Everything lands in **invitrodb v4.2**, EPA figshare record 6062623

**Why this is a poor primary endpoint despite the n:** sparse positives,
heavy cytotoxicity / solubility / interference confounding (301 of 1,813
compounds dropped for autofluorescence alone), and **no privileged mechanistic
link from a BDE or a dipole to "fraction of assays fired".** Use it to
*select compounds*, not as the target.

## B5. Zebrafish developmental toxicity
- **182 unique PFAS** (185 chemicals) from the EPA library,
  concentration-response, medium-throughput developmental assay; 56 of 185
  (30%) toxic; benchmark concentrations reported; DTXSID per chemical.
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC11281043/` **REPORTED**
- **139 PFAS**, 10 concentrations 0.015–100 µM, 6–120 hpf; 31 induced
  morphological effects; library 59% volatile. *J. Hazard. Mater.* 431 (2022)
  128615. **REPORTED**
- **58 PFAS** across 14 head-group classes + 2 mixtures, behaviour endpoints;
  most structurally diverse in vivo PFAS bioactivity study to date. **REPORTED**

**The hook:** the authors report that **low volatility was associated with
developmental toxicity (p < 0.01) while no association was found for five
other physicochemical parameters.** Volatility is logKaw. One of his
properties is the only physchem variable that mattered, and they used a
volatility decision tree for it.

**The catch:** 30% hit rate makes this partly classification; and 182 PFAS
from homologous series may give only 40–60 clusters.

## B6. BCF bioconcentration
**33 PFAS** with experimental log BCF, PFBA C4 → PFOcDA C18, CC BY 4.0,
`https://www.sciencedirect.com/science/article/pii/S0045653524020435`
**VERIFIED.** But the published MLR already reaches **R² 0.924, Q²_LOO 0.882
on four descriptors** — no headroom to contest. Field log BAF: 12–13 PFAS.

## B7. Serum half-life
**11 PFAS, 91 data points** (50 distinct species × sex), four species.
`https://www.mdpi.com/2305-6304/11/2/98`, CC BY, code at
`https://github.com/USEPA/CompTox-PFASHalfLife`. **VERIFIED.**
Mechanistically ideal — driven by protein binding and lipophilicity — but far
below any useful floor. Its supplement has descriptors and *predictions* for
4,136 PFAS across eight species; predictions, not labels.

---

# FAMILY C — Application properties (logKow, logKaw, dipole)

## C1. Surfactant CMC and surface tension — SurfPro

**Counts verified independently by me and by the audit agent.**
`https://github.com/BigChemistry-RobotLab/SurfPro`, **CC BY-NC-SA 4.0 — note
the NC clause if the platform ever goes commercial.**

- `surfpro_literature.csv`: **1,503 records; 51 contain fluorine; 50 OECD-2021
  PFAS; 47 at perfluoro chain ≥ 4.** Chain distribution C4:8, C5:4, C6:22,
  C7:3, C8:9, C10:1. Fluorine counts 4–26.
- Property coverage (all / fluorinated): **pCMC 1,359 / 50**; surface tension
  at CMC 932 / 18; Γmax 700 / 18; A_min 679 / 18; Π_CMC 707 / 6; pC20 636 / 6
- `train` + `test` = 1,475 records with 5 preset folds, 47 fluorinated
- Mirror: Zenodo NORMAN-SLE-S129, `https://zenodo.org/records/15861809`
- Paper: RSC *Digital Discovery* 2025, DOI `10.1039/d4dd00393d`, open access
- **SurfPro2** (relational version, RSC DD 5(10) 4063) exists — **size
  UNCONFIRMED**

**Mechanism — the cleanest case his non-BDE features will ever get**
- ΔG_mic ≈ RT·ln(CMC) is tail transfer from water into the micelle core. That
  **is logKow**, almost by definition.
- Γmax, Π_CMC and interfacial adsorption are **logKaw**.
- Headgroup–headgroup repulsion in the packed monolayer is **dipole**.
- HOMO–LUMO gap and the redox potentials are incidental — leave them out and
  say why.

**It also answers the LD50 coverage problem directly:** the labels sit exactly
where his property models are in domain (13+ F → 100% coverage). **The
anti-correlation is a property of LDToxDB, not of chemistry.** Switch endpoint
and it inverts.

**The caveat he needs to hear:** SurfPro has essentially **no replacement-end
fluorosurfactants** — one compound each at 1, 2 and 3 fluorines. If anything in
this project justifies commissioning new measurements, it is CMC and surface
tension for short-chain and fluorine-free candidates.

## C2. Fire-suppressing foam performance — most on-mission endpoint of all
*Database of Surfactant Structure and Properties to Aid in the Development of
Fluorine-Free, Fire-Suppressing Surfactants and Foams*, ACS Omega 2025,
10(37) 42270–42281, DOI `10.1021/acsomega.5c01726`.

- **71 surfactant molecular structures** (with SMILES) and **195 mixture
  formulations**; measured interfacial properties, foam properties, foam–fuel
  interaction metrics, and **gasoline and heptane fire suppression metrics**
- 126 entries with surface tension vs concentration; CMC for 130 materials
- Naval Research Laboratory data; proprietary surfactants removed; built
  explicitly to support ML models; prior work trained on AUC for fire
  suppression at various application rates
- **REPORTED — every download route failed for the audit agent.** Needs a
  browser that can reach ACS. Related: SERDP project
  07d70baf-a5c2-4265-b858-f72e217df6c7
- Recent competitor: *An Active Learning Framework for PFAS-Free Surfactant
  Discovery in Firefighting Foams*, ACS Omega 2025, 11(40) 61846

**The problem:** NRL concentrated on **silicone-containing** surfactants, so
most entries are fluorine-free and his PFAS-trained models are out of domain —
the LD50 anti-correlation in mirror image. The endpoint is perfect; the
coverage is wrong.

## C3. PFAS-coated surface wettability
**232 unique molecules, 4 head groups × 58 structures, C1–C7 including
branched** — exactly the fluorination range nothing else covers. CC BY 4.0,
data in `mg6c00228_si_001.zip`,
`https://pmc.ncbi.nlm.nih.gov/articles/PMC13760661` **VERIFIED.**
**But the labels are MD-simulated contact angles, not measurements.** Useful as
a clean substrate for the feature question; cannot support a performance claim.

## C4. Fluorinated battery electrolytes — oxidation potential IS the criterion
- **24,432 electrolyte molecules** in the JCESR Molecules database, RDKit and
  Mordred descriptors already generated
- **~10,000-solvent** high-throughput DFT dataset (HOMO–LUMO gap, dielectric
  constant, dipole), Nano Lett. 2025 DOI `10.1021/acs.nanolett.5c00797`
- **~1,000 fluorinated ether solvents** explored by DFT + MD + COSMO-RS + ML;
  fluorination degree, steric effects on ether oxygen, and fluorine proximity
  to ether oxygen dictate oxidation reactions
- "Electrolytomics": largest experimental ionic-conductivity dataset, **97
  fluorinated molecules**; fluorination gives high oxidative stability
- **Benchmark: gradient-boosting predicts electrolyte oxidation potential with
  MAE < 0.36 V** (`https://pmc.ncbi.nlm.nih.gov/articles/PMC13480788/`)
- All **REPORTED**

**The reframe:** here oxidation potential is not a feature feeding a model —
it *is* the screening criterion. "Does this fluorinated solvent survive 4.5 V"
is an oxidation potential question; linear sweep voltammetry distinguishes 4.5 V
from 4.25 V and that decides usability. His model reports MAE 0.233 V. **Not
directly comparable** (theirs predicts whole recipes, his single molecules) but
close enough that benchmarking is worth doing. Reduction potential governs the
anode side. **No downstream endpoint, no label scarcity, no detection floor —
just validation.**

## C5. Thermal stability, dielectric properties, gas permeability
**Could not confirm that any compiled, structure-resolved experimental dataset
exists.** **UNCONFIRMED — do not plan around these.**

---

# FAMILY D — Environmental fate and treatment (logKow, logKaw)

## D1. Soil–water sorption K_d / K_oc
*Modeling PFAS Sorption in Soils Using Machine Learning*, ES&T 59(15) 7678,
DOI `10.1021/acs.est.4c13284`, `https://pmc.ncbi.nlm.nih.gov/articles/PMC12020356/`

- **1,227 K_d entries over 47 PFAS and 451 soils from 47 studies**; dataset in
  `es4c13284_si_002.xlsx`; live tool at
  `https://hydrogeochem.geo.uni-tuebingen.de/pfas` **VERIFIED**
- **Widest chemical coverage of any endpoint here**: PFCA C2–C14, PFSA C4–C10,
  PFPA C6–C10, PFPiA C12–C16, FOSA C4–C8, FOSAAs, FTOH 4:2–10:2, FTS, GenX,
  ADONA, Cl-PFAES, cationic and zwitterionic PFAS
- **The published model's three PFAS-side features are MW, logKow and charge
  density** — so the incumbent already uses a logKow. The achievable claim is
  narrow: "my DFT logKow beats OPERA's estimate."
- Caveats: **1,227 records = 47 compounds → ≈20 effective clusters → floor
  8–10%**; the soil axis carries most of the variance; labels are heterogeneous
  (94 from reported K_oc, 184 from isotherm fits); soil properties are
  KNN-imputed from SoilGrids
- Companions: 44 PFAS × 405 soils from 35 reports, ES&T DOI
  `10.1021/acs.est.4c11313`; a separate 435-entry K_d database with K_OC and
  K_MIN normalisation

## D2. Air–water interfacial adsorption K_aw — purest logKaw test
- Brusseau 2019 QSPR: **42 individual PFAS** — homologous PFCAs and PFSAs,
  branched perfluoroalkyls, polyfluoroalkyls, alcohol PFAS, nonionic PFAS
- Chemosphere 281 (2021) 130829, DOI `10.1016/j.chemosphere.2021.130829` —
  largest compilation at environmentally representative ionic strengths
- Chemosphere 2023, `S0045653523022294` — **a 1-descriptor QSPR overpredicts
  log K_aw for large-headgroup PFAS; a 2-descriptor model succeeds.** Direct
  opening: that second descriptor slot is where a DFT logKaw goes.
- Water Research 284 (2025) 123952, DOI `10.1016/j.watres.2025.123952` —
  meta-analysis of **74 studies** (27 physical PFAS, 10 surface-science /
  modelling, 38 hydrocarbon) compiling K_aw and Langmuir parameters.
  **Compound count and data availability UNCONFIRMED — thirty minutes of
  checking decides whether this outranks albumin.**
- These coefficients are derived from surface-tension data, so this is the
  **same measurement family as SurfPro**. Surface tension → CMC → Γmax → K_ia
  → soil transport is one physics chain with his partition coefficients at the
  centre.
- Regulator-facing: the EPA dilution-attenuation soil screening model was
  revised to account for air–water interfacial adsorption.

## D3. GAC and ion exchange
- 18 PFAS / 255 batch sorption entries across granular, powdered and colloidal
  AC with metadata on AC properties and solution chemistry; log K* for
  perfluoroalkyl acids 1.27–2.43 **REPORTED**
- **No compiled multi-PFAS isotherm dataset with released data found.**
  Capacity depends as much on the carbon as on the molecule. **Deprioritise.**

## D4. Membrane rejection (RO / NF)
**Not yet surveyed. Open gap.**

---

# FAMILY E — Direct property validation (all six features are the target)

## E1. Experimental physicochemical property compilations

**This is the path where his models are the deliverable, not features.** And
there is a specific, published claim to contest.

*Physicochemical Property Models for Poly- and Perfluorinated Alkyl Substances
and Other Chemical Classes*, PubMed `40921046`:
- QSPR models for **octanol-water partition coefficient, water solubility,
  vapour pressure, boiling point, melting point, and Henry's law constant**
- **Over 200,000 experimental property value records extracted from publicly
  available sources**
- Headline finding: **global models trained on diverse chemical classes gave
  MORE accurate PFAS predictions than models trained only on PFAS.**
  That is a direct challenge to a PFAS-specific DFT approach, and a clean
  hypothesis to test. **REPORTED**

EPA's own account agrees: curated experimental data, a PFAS-only model, and
"model performance for PFAS is similar to CADASTER models which were trained
on PFAS substances" — i.e. PFAS-specific training bought little.

**Other compilations**
- **PHYSPROP** — 43,000+ compounds with experimental melting and boiling
  points, water solubility, logKow, vapour pressure, pKa, Henry's law
  constant, **and atmospheric OH radical rate constants**;
  `https://episuite.dev/assets/help/ecosar/physprop_database.html` **REPORTED**
- **ITRC PFAS Technical/Regulatory Guidance §4**, Table 4-1 — Henry's law
  constants in multiple unit conversions, plus solubility, pKa, vapour
  pressure, CMC, density, melting and boiling points.
  `https://pfas-1.itrcweb.org/4-physical-and-chemical-properties/` **REPORTED**
- EPA CompTox / OPERA predicted + experimental values
- ATSDR Toxicological Profile for Perfluoroalkyls, Chapter 4 — per-compound
  tables of vapour pressure, Henry's law, log K_oc, pKa

**The honest difficulty, stated by every source:** PFAS physchem data is
scarce and wildly variable. logKow for PFOA and PFOS is reported as "not
measurable". pKa values scatter because micellization interferes. Acid and
anion forms differ, and salt-form values get mixed in. **Any benchmark here
needs critical evaluation of the experimental values first — which is exactly
the kind of work Nate already did for his DFT partition benchmarking.**

**Why this route is attractive anyway:** no downstream endpoint, no detection
floor, no label-coverage anti-correlation. Just "are his DFT properties more
accurate than OPERA/EPI Suite on fluorinated chemistry." And the published
claim that global models beat PFAS-specific ones is a target worth shooting at.

---

# FAMILY F — Analytical identification (logKow, geometry)

## F1. Retention time and collision cross section
- **FluoroMatch IM**, ES&T 2025, DOI `10.1021/acs.est.4c13846` — open-source
  PFAS ion-mobility analysis with a **database of 194 PFAS ions**; CCS
  matching, formula prediction, homologous series detection, mass defect
  filtering; community-expandable **REPORTED**
- **Each homolog with an additional CF2 steadily increases in both RT and
  CCS** — a clean monotone homologous relationship
- CCS prediction from fingerprints by ML is established
  (`https://pmc.ncbi.nlm.nih.gov/articles/PMC9572128/`)
- Cross-class models trained on 827 RTs and 357 CCS values (pharmaceuticals);
  method proven, PFAS-specific application open
- Suspect libraries with measured + predicted RT/CCS for 562 target and 849
  suspect compounds; a separate library for 1,590 halogenated organics
- Wellington PFAC30PAR: CCS measured for 30 PFAS standards

**The structural advantage: label noise is low.** CCS is unaffected by matrix
or chromatography, reproducibility ~3–6% for travelling-wave instruments, RT
prediction accuracy ±1–3 min. Against LD50's irreducible 0.243 log units,
**this is the only endpoint surveyed where the label floor is not the binding
constraint.** RT on reverse-phase LC *is* a hydrophobicity measurement, so
logKow is governing physics. And IMS reportedly helps most for **short-chain**
detection — the replacement end.

**Limit:** 194 PFAS ions, homologous series collapse K hard.

---

# Still unsurveyed — remaining gaps

1. **Membrane rejection** (RO, NF) — logKow and molecular size
2. **Fluorinated refrigerants / HFOs** — GWP, atmospheric lifetime, OH rate
   constants. PHYSPROP carries OH rate constants for 43,000 compounds, so a
   fluorinated subset may be extractable. BDE governs H-abstraction by OH.
3. **Food-packaging and textile migration** — diffusion, logKow
4. **Aqueous solubility of PFAS specifically** — partly inside Family E
5. **pKa of PFAS** — his pipeline computes protonation states; data is scarce
   and micellization-confounded
6. **Fluoropolymer gas permeability**
7. **Fluorine in pharmaceuticals and agrochemicals** — by data volume the
   largest fluorine application of all (ChEMBL-scale), and precisely the
   lightly-fluorinated space where his domain coverage is weakest. Metabolic
   stability, pKa shift, membrane permeability.

---

# What I would check next, in order, and why

1. **Download the hTTR Zenodo file** (DOI `10.5281/zenodo.17279729`, 38 kB).
   One download. If it holds >80 PFAS it may outrank albumin as the best
   bioactivity endpoint.
2. **Get Bentel Table 1** (34 PFAS, deF%, with SDs). The highest-expected-effect
   endpoint, and the table is in an openly accessible PDF.
3. **Open the air–water meta-analysis** to get its compound count. Thirty
   minutes decides whether it belongs at #2.
4. **Open the ACS Omega foam SI** on a browser that can reach ACS.
5. **Open the soil sorption SI** (`es4c13284_si_002.xlsx`) — verified to exist,
   widest chemical coverage anywhere.
6. **Pull the degradation-kinetics dataset** behind the R² 0.568 model. Weakest
   published benchmark found, and the authors name bond energy as the driver.

---

# GAP CLOSING ROUND 2

## D4. Membrane rejection (NF / RO) — **data is on GitHub, so immediately profilable**

*Mechanistic Insights into PFAS Rejection in Nanofiltration and Reverse
Osmosis from Data-Driven Analysis* — Tomsovic, Gu, Doudrick & Straub, ES&T,
DOI `10.1021/acs.est.6c02287`;
open copy `https://pmc.ncbi.nlm.nih.gov/articles/PMC13173650/`

- **2,353 data points from 60 literature studies across 111 commercial and
  lab-synthesised RO and NF membranes** — described by the authors as the
  largest PFAS rejection dataset assembled to date
- XGBoost trained on it; outliers below 0.50 rejection excluded to focus on the
  practically relevant range
- **Source data and scripts are public on GitHub:**
  `https://github.com/17609858895/PFAS-membrane-rejection-validation`
  — the validation analysis retains records with rejection ≥ 0.50 from
  worksheet `PFAS_literature_dataset_2b`, giving **2,424 records from 61
  studies, 112 membranes and 37 PFAS** **VERIFIED (counts read from the repo
  description)**

**Practical advantage over everything else in this catalogue:** the sandbox can
reach GitHub. This is the only large PFAS endpoint dataset I can download and
profile without going through a paywall or an ACS/EPA host. If the goal is to
get *a* real test running quickly, this is the shortest path to labelled data
in hand.

**Mechanism and the caveat.** The published interpretation is that **size
exclusion and electrostatic interactions dominate** rejection. So logKow is
relevant but not obviously governing — molecular size and charge may carry
most of it, and his dipole model could matter for the electrostatic term.
Worse, **37 PFAS → roughly 15–20 effective clusters → floor ~10%**, and as
with soil sorption the *membrane* axis (112 membranes) carries much of the
variance rather than the molecule. Check the variance decomposition first.

**Wider context datasets** (not PFAS-specific, useful as baselines):
- 2,200 data points, **240 distinct emerging contaminants**, 71 polyamide
  membranes, with molecular structure embedding. `S0376738825013377`
- 1,906 rejection measurements, **228 organic compounds**, 39 membrane types —
  **MACCS was the best-performing fingerprint**, with SHAP interpretation.
  `S0376738824005210`
- A 50-source database of organic micropollutant rejection, XGBoost
  recognising size exclusion and electrostatic mechanisms. `S0043135424015768`
- Older: 701 points / 84 compounds with neural networks (R 0.91–0.95)

---

# FAMILY G — Atmospheric fate and fluorinated gases (BDE, HOMO–LUMO gap)

## G1. Atmospheric lifetime and GWP of fluorinated gases — **the other replacement problem**

This is structurally the same problem as PFAS replacement, in a different
industry: the Kigali Amendment to the Montreal Protocol calls for an **85%
phase-down in GWP-weighted HFC production**, so HFCs are being replaced by
hydrofluoroolefins (HFOs). Screening those replacements means predicting
atmospheric lifetime and GWP.

**Why Nate's features are mechanistically central here**
- **HFOs have a carbon–carbon double bond that is highly reactive to OH
  radicals, giving atmospheric lifetimes of days to weeks versus years to
  decades for HFCs.** Short lifetime *is* designed degradability — the same
  concept as designed-degradable PFAS, measured in the atmosphere instead of
  water.
- Atmospheric lifetime is computed from the **OH radical rate constant**,
  measured relative to a reference compound: τ_sample = τ_CH4 ×
  (k_sample/k_ref) × (k_ref/k_CH4), with τ_CH4 = 12 yr and
  k_CH4 = 6.5 × 10⁻¹⁵ cm³/molecule·s. So the underlying measurable is an OH
  rate constant.
- **OH attack proceeds by H-abstraction (governed by C–H bond strength — BDE)
  and by addition across the double bond (governed by frontier orbital
  energies — HOMO–LUMO gap).** Both are models he has. This is one of the few
  places his gap model, which looked incidental everywhere else, is
  mechanistically load-bearing.

**Data**
- **WMO/NOAA Scientific Assessment of Ozone Depletion 2022, Chapter 2 (HFCs),
  Table 2-1 and Annex** — lifetimes and 100-year GWPs for the most abundant
  HFCs. Examples: HFC-134a (CH2FCF3) 14 yr / GWP 1470; HFC-23 (CHF3) 228 yr /
  14,700; HFC-43-10mee (CF3CHFCHFCF2CF3) 17 yr / 1610; others at 5.4, 30 and
  51 yr with GWPs 749, 3820, 5900.
  `https://csl.noaa.gov/assessments/ozone/2022/downloads/Chapter2_2022OzoneAssessment.pdf`
  **REPORTED — the Annex is the actual table to extract; compound count not yet
  confirmed, likely tens rather than hundreds.**
- **PHYSPROP contains experimental atmospheric OH radical rate constants across
  43,000+ compounds** (alongside logKow, vapour pressure, pKa, Henry's law).
  **The fluorinated subset is the prize here and its size is UNCONFIRMED** —
  worth extracting.
- **NIST SOURCE database / REFPROP** — thermophysical property data for HFO,
  HCFO and HCO refrigerant blends, surveyed in *J. Chem. Eng. Data* 66(6) 2335
  (`https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=931893`). This is
  thermophysics (densities, heat capacities, VLE), **not** lifetime or GWP —
  useful for the *performance* half of replacement screening.
- Individual values are scattered through the literature and the patent record,
  e.g. HCFO-1233zd(E) at a 26-day lifetime and ODP 0.00034.

**A finding that matters for the whole platform concept.** Ozonolysis of HFOs
and HCFOs produces **HFC-23, PFC-14 and CFC-13** — and PFC-14 is the most
abundant perfluorocarbon in the atmosphere, with a lifetime of **at least
50,000 years** and a GWP of 7490; HFC-23 has a 228-year lifetime and a GWP of
14,700; CFC-13 is a known ozone-depleting substance with a 640-year lifetime.
ES&T 59(48) 26031.

> **A "replacement" designed to degrade fast can degrade into something far
> worse than what it replaced.** That is a direct warning for a PFAS
> replacement platform, and it argues that the platform should score
> **transformation products**, not just the parent. Nate's per-bond BDE model
> is well suited to that: it predicts which bond breaks, which tells you what
> fragment you get.

**Verdict:** the mechanism fit is excellent — it is the only endpoint where BDE
*and* gap are both governing. But the compiled compound counts look small
(tens for the Ozone Assessment tables) and the PHYSPROP fluorinated subset is
unmeasured. **Promising, needs a data-extraction pass before ranking.**

## G2. Transformation-product persistence — a gap nobody is filling
Suggested by G1 rather than found as a dataset. No compiled dataset located.
But it is the question his per-bond BDE model answers most naturally, and the
HFO-to-PFC finding above shows the stakes. **Flagged as a research gap, not a
testable endpoint today.**

---

# Updated master-table additions

| # | endpoint | n (compounds) | existing model to beat | his key features | status | verdict |
|---|---|---|---|---|---|---|
| 22 | PFAS membrane rejection (NF/RO) | **37 PFAS**, 2,424 records | XGBoost; size exclusion + electrostatics | logKow, dipole | VERIFIED | **easiest data to get** |
| 23 | Organic solute rejection (broader) | 228–240 compounds | MACCS fingerprint ML | logKow | REPORTED | baseline reference |
| 24 | Atmospheric lifetime / GWP of F-gases | tens (Ozone Assessment); PHYSPROP subset unknown | lifetime-from-OH-rate convention | **BDE + gap** | REPORTED | best mechanism fit, needs data pass |
| 25 | Transformation-product persistence | no dataset | none | **BDE** | — | open research gap |

---

# Remaining gaps after this round

1. **Food-packaging and textile migration** — diffusion coefficients, logKow
2. **Fluoropolymer gas permeability** — not yet searched
3. **Aqueous solubility of PFAS specifically** — partly inside Family E
4. **pKa of PFAS** — scarce and micellization-confounded
5. **Fluorine in pharmaceuticals and agrochemicals** — ChEMBL-scale, and the
   lightly-fluorinated space where his domain coverage is weakest. Metabolic
   stability, pKa shift, permeability.
6. **The PHYSPROP fluorinated OH-rate subset** — extraction job, could turn
   G1 from "promising" into a ranked endpoint

---

# GAP CLOSING ROUND 3 — primary uses and toxicology

## H1. Regulatory toxicity values — points of departure and RfDs

The endpoints regulators actually use. **Critical effects across agencies are
immune function, offspring development, liver, and serum lipids.**

- **Hepatocellular hypertrophy benchmark doses span three orders of magnitude
  across chain length** — long-chain PFAAs 0.281 mg/kg/day (PFUnDA) to 1.96
  (PFDoDA), short-chain 121 (PFBA), 97.9 (PFBS), 392 mg/kg/day. *Toxicol. Sci.*
  179(2) 262, `https://academic.oup.com/toxsci/article/179/2/262/5879299`
  **VERIFIED.** A ~1,400× dynamic range is a large expected effect — exactly
  the shape that makes a small-n endpoint viable.
- **EPA IRIS Toxicological Reviews**, one per compound, each with a PODs table.
  Example: PFBA review `https://iris.epa.gov/static/pdfs/0701tr.pdf` Table 5-4
  gives PODs and POD_HED for thyroid, liver and developmental endpoints.
  **REPORTED**
- **Burgoon et al. 2023** — a compilation of PFOA points of departure across
  species and studies, with the serum-concentration basis for each (monkey
  19 µg/ml for increased liver weight; mouse 1 mg/kg-day for growth deficits;
  0.94 mg/kg-day NOAEL for immune suppression; 4.35 µg/ml for lipid parameters
  and relative liver weight). `https://tera.org/Alliance%20for%20Risk/Projects/Submission/Burgoon_et_al_2023.pdf`
  **REPORTED**
- **EPA's PFAS toxicity value database** — derived RfDs for several PFAS.
  Mentioned in SOT abstracts (`https://stacks.cdc.gov/view/cdc/207830/cdc_207830_DS1.pdf`),
  which also note a comparison of in vitro and in vivo points of departure for
  PFAS. **UNCONFIRMED location.**
- State compilations with per-compound PODs: Washington DOH (`331-673.pdf`),
  Hawaii DOH risk evaluation, New Jersey DWQI appendices (BMD methodology,
  e.g. relative liver weight increase at 5,585.5 ng/ml serum PFOS), Minnesota
  MDH. **REPORTED**

**Verdict:** n is small (tens of PFAS with derived values) and the values are
agency-curated rather than raw measurements, so the "label" is a regulatory
judgment. But the chain-length dynamic range is enormous. **Best used as a
validation target, not a training set.**

## H2. In vitro hepatic and cellular toxicity

- **54 PFAS, in vitro hepatic clearance (Cl_int)** across 13 structural
  categories (carboxylic and sulfonic acids, sulfonamides, non-fluorine
  halides), pooled primary human hepatocytes with targeted LC-MS substrate
  depletion. *Toxics* 12(9):672, DOI `10.3390/toxics12090672` **VERIFIED**
  - **Severe censoring problem:** of 73 compounds evaluated, abiotic loss
    (hydrolysis, volatilisation) affected 30, **only 11 were metabolically
    cleared, and only 4 had Cl_int above the measurable threshold.** The
    label is mostly "no measurable clearance". Classification at best.
- **73 PFAS** selected for in vitro toxicokinetic evaluation to cover
  lesser-studied alcohols, amides and acrylates; GC-MS/MS measurement of
  **human plasma protein binding and hepatocyte clearance**. **VERIFIED**
- **42 unique PFAS**, human placental trophoblast (JEG-3) high-throughput
  screen: **viability, proliferation, mitochondrial membrane potential, with
  EC50s**; gene expression and migration disrupted well below the cytotoxicity
  threshold. `https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9081605/` **VERIFIED**
- **33 PFAS**, transcriptomics in differentiated HepaRG cells plus MTT
  cytotoxicity. *Arch. Toxicol.* DOI `10.1007/s00204-026-04429-5` **VERIFIED.**
  Censoring again: many of the 33 were not cytotoxic at 500 µM or above. The
  dominant transcriptomic pattern across the panel was a broadly comparable
  pathway response, clearest in **lipid and xenobiotic metabolism**.
- **30 substances** (AFFF formulations, PFAS, clinical drugs) in HepaRG with
  high-throughput transcriptomics, deep learning on cell morphology images,
  and liver enzyme leakage with benchmark dose analysis → **gene- and
  pathway-level transcriptomic points of departure**.
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC11823446` **VERIFIED**
- **Hoover et al. — 24 single PFAS and 1,380 binary mixtures**, QSAR on 195
  1D/2D descriptors, pIC50 from MTT. **The mixture data is unusual and
  potentially valuable** — mixture toxicity is a question nobody can answer
  well, and 1,380 binary combinations is real n even from 24 parents.
  Via scoping review `https://pubs.rsc.org/va/article/5/6/1527/1238712/` **REPORTED**

**Pattern across this family:** PFAS are mostly *not* acutely cytotoxic, so
in vitro viability endpoints are heavily censored and the positives are sparse.
Transcriptomic PODs and mitochondrial endpoints give continuous readouts and
are the better targets. The mixture dataset sidesteps the n problem entirely.

## H3. Plant and crop uptake — agriculture, and a clean per-CF2 relationship

**Newly compiled and promising.** *Predicting Bioconcentration Factors and
Concentrations of PFAS in Plants with Machine Learning*, ES&T, DOI
`10.1021/acs.est.6c10458` (published ~2 months ago):
- **21 PFAS × 11 crops × 11 plant tissue compartments**, plus diverse soil
  properties, cultivation conditions and PFAS structural features
- Four ML models trained on it **VERIFIED**

**The structure-property relationship is explicit and log-linear in chain
length** — which is exactly what a partition-coefficient model should capture:
- **Root concentration factors increase with chain length, while shoots show
  the opposite dependence** (short-chain PFAS translocate, long-chain persist
  in soil / stay in roots)
- EPA study: **0.54–0.58 log decrease per CF2 group in fruit–soil
  concentration factors** — a clean additive-per-CF2 slope
  `https://www.epa.gov/sites/default/files/2019-11/documents/508_pfasplantcompartments.pdf`
- Bioaccumulation factors for ΣPFAS in crops range **0.36 to 48.0**
- Emerging PFAS (F-53B, 6:2Cl-PFAES, 8:2Cl-PFAES) are strongly sequestered in
  roots, **BAF 139.8–226.7**, with poor translocation to shoots
- Transpiration stream concentration factors (TSCF) and a "retarded uptake"
  parameter R have been introduced to explain slow transfer across root
  epidermis biomembranes

**Other compilations**
- Arcadis/NCASI review **Table B-1: literature soil-to-plant and
  solution-to-plant transfer factors for PFAS across six edible crop
  categories** `https://ncasi.org/wp-content/uploads/2020/03/Arcadis-PFAS-Residuals-Modeling-v1-1.pdf` **REPORTED**
- iScience review with per-species, per-organ BAF tables
  `https://www.cell.com/iscience/fulltext/S2589-0042(22)00331-5` **REPORTED**
- Mechanisms review, *Ecotoxicol. Environ. Saf.* 2026, `S0147651326002174`

**Caveat:** like soil sorption and membranes, the biological axis (11 crops ×
11 compartments × soil properties) probably carries more variance than the
molecule. 21 PFAS → maybe 10–12 clusters → floor ~13%. But the per-CF2 slope is
a large, clean effect.

## H4. Textile, paper and coating repellency — primary PFAS use, no compiled dataset

**The structure-property insight is sharp and chain-length specific.** Repeated
across the patent literature: *the important surface property is not the static
contact angle but the dynamic — specifically the receding contact angle — and
while the advancing water contact angle is independent of fluoroalkyl side-chain
carbon number, the receding contact angle is not.* That is a direct chain-length
dependence in the property that actually governs performance.

Scattered experimental values:
- Surface energies as low as **6 mN/m**; water contact angles 128–155° on
  treated cotton; oil repellency reported as **ordinal grades** from the
  hydrocarbon test series (n-tetradecane, n-dodecane, n-decane)
- Cross-linked fluoropolymer coatings on cellulose: WCA 139°, oil repellency
  grade 4. *Polymers* 13(5) 723, DOI `10.3390/polym13050723` **VERIFIED (single
  study, small table)**
- Short-fluorocarbon-chain replacement agents: di-short-chain finishing agent
  giving WCA 154.1° and grade 4 for both water and oil. *Molecules* 28(8) 3369,
  DOI `10.3390/molecules28083369` **VERIFIED (single study)**
- Historically side-chain fluoroalkyl groups in commercial agents had **at
  least 8 carbons**, which is precisely the chemistry being replaced

**Verdict: no compiled dataset exists.** Values live in individual papers and
patents, the key metric is ordinal (grades 1–8), and performance depends on
substrate and application method as much as molecule. **This is a primary PFAS
use with no usable public endpoint — a genuine gap, and a candidate for
"commission new measurements" alongside short-chain CMC.**

## H5. Food-contact migration

- **23 PFAS screened across 25 paper and board packaging materials** with
  migration to 50% ethanol, 95% ethanol and Tenax at varied time and
  temperature. **Diffusion coefficients reported: 4.80×10⁻¹³ to 2.84×10⁻¹¹
  cm²/s into Tenax, and 6.90×10⁻¹⁸ to 4.33×10⁻¹⁷ cm²/s into rice** — a
  continuous, modelable quantity spanning orders of magnitude. **REPORTED**
- A validated method for **73 PFAS across 15 classes** in paper and plastic
  food contact materials, `S0045653526000019` **REPORTED**
- 119 single-use packaging samples from 17 countries; 29 PFAS in paper straws;
  migration percentages for PFCA series (e.g. ~40% of PFHpA into 50% ethanol
  after 20 min, rising to ~60% after another 10 min)
- Migration follows **Fick's first law**, proportional to concentration in the
  paper, with a diffusion coefficient as the molecular parameter

**Verdict:** diffusion coefficients are the right target and logKow plus
molecular size should govern them, but n is ~23 PFAS and the matrix (paper
grade, simulant, temperature, contact time) dominates. **Moderate.**

## H6. Enzymatic C–F cleavage — the enzyme side, not the molecule side
*Enzymatic carbon-fluorine bond cleavage by human gut microbes*, bioRxiv
`2024.07.15.601322`. ML models trained on **41-amino-acid segments from protein
C-termini predicted defluorination activity with 83% accuracy** (95% using
full-length protein features), with MD simulations and alanine scanning.
**VERIFIED.**
This models the *enzyme*, not the substrate, so Nate's molecular features do
not apply directly. But it is the live frontier for biological defluorination
and a potential collaboration surface — his per-bond BDE would supply the
substrate-side term that this work lacks.

## H7. Fluorine in pharmaceuticals — largest fluorine application, awkward fit

Fluorine appears in up to **50% of the most profitable drugs**, so by data
volume this dwarfs everything else. Two usable angles:

**The pKa angle — clean, quantitative, and his pipeline computes protonation
states.** A review table gives the fluorination series directly:
```
CH3CO2H    4.76      CH3CH2NH2    10.7
FCH2CO2H   2.59      FCH2CH2NH2    8.97
F2CHCO2H   1.24      F2CHCH2NH2    7.52
CF3CO2H    0.23      CF3CH2NH2     5.70
```
`https://blumberginstitute.org/wp-content/uploads/2025/04/Fluorine-Bioisosterism-Part-1.pdf`
**VERIFIED (small table).** ~4.5 pKa units per three fluorines is a very large,
very clean effect. Larger compilations would need assembling from ChEMBL.

**The C–F cleavage angle — BDE is directly relevant.** Radiodefluorination of
¹⁸F radiotracers is a real failure mode: metabolism cleaves the C–F bond and
releases fluoride, which accumulates in bone. Stabilising the C–F bond
(including by deuterium insertion) is an active design problem.
`https://pmc.ncbi.nlm.nih.gov/articles/PMC6332123/` **VERIFIED.**
**This is a per-bond BDE question in a field with enormous data and money**, and
it is the one place where "which C–F bond breaks" matters for a reason
completely unrelated to the environment.

**Metabolic stability data itself:** human liver microsome half-lives and Cl_int
are measured routinely, but **no fluorine-specific compiled dataset was found**
— values are scattered through patents and individual papers. ChEMBL would need
querying and filtering for fluorinated subsets. **UNCONFIRMED as a ready
dataset; large as a potential one.**

---

# Updated master-table additions

| # | endpoint | n (compounds) | existing model to beat | his key features | status | verdict |
|---|---|---|---|---|---|---|
| 26 | Hepatocellular hypertrophy BMD | tens | agency BMD methodology | logKow | VERIFIED | huge dynamic range, tiny n |
| 27 | Regulatory PODs / RfDs | tens | none (agency judgment) | logKow | REPORTED | validation target |
| 28 | In vitro hepatic clearance Cl_int | 54 (only 4 measurable) | none | logKow | VERIFIED | severely censored |
| 29 | Trophoblast viability / MMP EC50 | 42 | none | logKow, dipole | VERIFIED | fair |
| 30 | HepaRG transcriptomic POD | 30–33 | none | logKow | VERIFIED | continuous readout, good |
| 31 | PFAS binary mixture pIC50 | 24 parents, **1,380 mixtures** | QSAR on 195 descriptors | logKow | REPORTED | **unusual n via mixtures** |
| 32 | Plant/crop BCF | **21 PFAS × 11 crops × 11 tissues** | 4 ML models (2026) | **logKow** | VERIFIED | clean per-CF2 slope |
| 33 | Soil-to-plant transfer factors | six crop categories | literature TFs | logKow | REPORTED | moderate |
| 34 | Textile/paper repellency | no compiled set | none | logKaw, dipole | — | **primary use, no data** |
| 35 | Food-contact diffusion coefficient | 23 PFAS | none | logKow, size | REPORTED | moderate |
| 36 | Enzymatic defluorination (enzyme-side) | protein-level | 83–95% accuracy ML | BDE (substrate side missing) | VERIFIED | collaboration surface |
| 37 | Fluorination → pKa shift | small tables; ChEMBL-scale possible | none compiled | protonation states | VERIFIED | very large clean effect |
| 38 | ¹⁸F radiotracer defluorination | scattered | none | **BDE** | VERIFIED | per-bond BDE, big field |

---

# Remaining unsurveyed after round 3

1. **Fluoropolymer gas permeability** — not searched
2. **Semiconductor / electronics use endpoints** (etch rates, dielectric
   constant of process fluids) — not searched
3. **Cosmetics** — not searched
4. **Chrome plating mist suppressant performance** — not searched
5. **Aquatic ecotoxicity compilations** (fish, Daphnia, algae) beyond the small
   QSAR papers already noted
6. **Estrogen / androgen receptor and other Tox21 nuclear receptor panels** for
   the PFAS subset specifically
7. **The PHYSPROP fluorinated OH-rate subset** — extraction job
8. **ChEMBL fluorinated-subset metabolic stability** — query job
9. **Aqueous solubility and vapour pressure of PFAS specifically** — partly
   inside Family E

---

# GAP CLOSING ROUND 4

## I1. Aquatic ecotoxicity — big generic datasets, PFAS subset needs extracting

**The generic datasets are large and downloadable. The PFAS subset inside them
is unmeasured, and extracting it is one of the highest-value jobs on the list.**

- **US EPA ECOTOX Knowledgebase** is the master source and ships as a flat
  ASCII archive: `ecotox_ascii_<date>.zip` from `https://cfpub.epa.gov/ecotox`
  — tables for tests, results, species, chemicals, references. **Fully
  downloadable, no paywall.** **VERIFIED (download mechanism described in the
  Nature Sci. Data paper below)**
- **Curated mode-of-action data and effect concentrations**, Nature *Scientific
  Data*, DOI `10.1038/s41597-023-02904-7` — a pipeline for harvesting and
  summarising effect concentrations from ECOTOX for **algae, crustaceans and
  fish across more than 3,300 environmentally relevant chemicals**, with modes
  of action researched from literature. **VERIFIED**
- **2,697 organic chemicals** with empirical *and* QSAR-predicted ecotoxicity
  for algae, daphnia and fish across six endpoints, restricted to OECD
  recommended species; empirical counts include Daphnia acute n=202 and algae
  acute n=201. *Data in Brief*, DOI `10.1016/j.dib.2023.109719`,
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC10641136/` **VERIFIED**
- **Daphnia magna acute pLC50**: 1,026 training / 327 test / 660 additional
  evaluation compounds, QSAR R² 0.67–0.77. *Toxics* 14(6) 498, DOI
  `10.3390/toxics14060498` **VERIFIED**
- A regulation-oriented curated aquatic toxicity dataset of **17,514 chemicals
  across six ecotoxicological endpoints** **REPORTED**
- Fish early-life-stage: 223-compound FELS database with matched Daphnia and
  algae values; chronic and acute Daphnia available for 103 compounds. *Environ.
  Toxicol. Chem.*, DOI `10.1002/etc.4607` **VERIFIED**
- 338-compound set with Daphnia EC50 for 259, used for fish FELS prediction
  from daphnid toxicity **plus quantum chemistry descriptors** — a methodological
  precedent for exactly the kind of feature Nate has. DOI
  `10.1080/1062936X.2021.1874514` **VERIFIED**
- Baselines to beat: **ECOSAR** uses chemical-class QSARs with an expert
  decision tree, including separate classes for **anionic and nonionic
  surfactants** — which is where most PFAS land. VEGA and T.E.S.T. are the
  other two standard platforms.

**Why this matters.** Earlier rounds found PFAS-specific aquatic QSARs built on
only 26 PFAS. But ECOTOX itself is downloadable, and nobody has reported how
many PFAS sit inside it with quality-screened algae / Daphnia / fish endpoints.
**A PFAS subset of ECOTOX could plausibly be 50–200 compounds with real
chain-length coverage, and ECOSAR's surfactant classes give a published
baseline to beat.** This is an extraction job, not a literature hunt, and it
could produce the largest PFAS-specific toxicity label set available.

**Action: download the ECOTOX ASCII archive, filter to OECD species and
quality criteria, then intersect with an OECD/EPA PFAS structure list
(e.g. EPAPFASINV, 430 structures) and count.**

## I2. Fluoropolymer gas permeability — poor fit, documented so it can be dropped

- The measured quantities are **permeability (Barrer), gas-pair selectivity,
  fractional free volume (FFV) and Tg**, framed against **Robeson tradeoff
  plots**. Free volume is measured by positron annihilation lifetime
  spectroscopy.
- Examples span Teflon AF, Hyflon AD, Cytop, Nafion, poly(PFMD),
  poly(PFMMD): e.g. 57 mol% perfluoro(2-methylene-1,3-dioxolane) membranes at
  H2/CH4 selectivity 130 with H2 permeance 700 gpu; FSPI-60 at He 590 Barrer
  with He/CH4 selectivity 634. *Membranes* 10(12) 394, DOI
  `10.3390/membranes10120394` **VERIFIED (single-study tables)**
- Mechanistically there *is* a hook: permeability decomposes as P = S × D, and
  **fluoropolymers and fluorinated liquids show higher He/gas solubility
  selectivity than their hydrocarbon analogues** — a solubility effect, which
  is partition physics.

**But the entity is a polymer, not a small molecule.** Nate's models take a
SMILES for a discrete molecule; these labels attach to repeat units, copolymer
ratios, processing history and film thickness (physical aging and CO2
plasticisation both shift the numbers). No compiled structure-resolved dataset
was found — values are scattered across papers and patents.

**Verdict: drop this one.** Recorded so it is not re-searched.

---

# Updated master-table additions

| # | endpoint | n (compounds) | existing model to beat | his key features | status | verdict |
|---|---|---|---|---|---|---|
| 39 | **ECOTOX PFAS subset** (algae/Daphnia/fish) | **unknown — extract it** | ECOSAR surfactant classes, VEGA, T.E.S.T. | logKow | VERIFIED source | **highest-value extraction job** |
| 40 | Daphnia magna acute pLC50 (generic) | 1,026 / 327 / 660 | QSAR R² 0.67–0.77 | logKow | VERIFIED | PFAS subset unknown |
| 41 | Fish FELS from daphnid + quantum chemistry | 338 (259 with Daphnia EC50) | QSAAR, 8 descriptors | gap, dipole | VERIFIED | methodological precedent |
| 42 | Fluoropolymer gas permeability | polymer-level | Robeson tradeoff | — | VERIFIED | **drop — wrong entity** |

---

# Status of the sweep

**Covered so far: 42 endpoints across seven families** — degradation and
destruction, binding and bioactivity, application properties, environmental
fate and treatment, direct property validation, analytical identification, and
atmospheric fate — plus regulatory toxicity values, in vitro hepatic and
cellular toxicity, plant uptake, consumer-product migration, and aquatic
ecotoxicity.

**Three extraction jobs that would each likely beat anything found by further
literature searching:**
1. **ECOTOX ASCII archive** → PFAS subset with algae/Daphnia/fish endpoints.
   Downloadable, no paywall, baseline already exists in ECOSAR.
2. **PHYSPROP** → fluorinated subset with experimental atmospheric OH rate
   constants (plus logKow, vapour pressure, pKa, Henry's law).
3. **ChEMBL** → fluorinated subset with human liver microsome stability and
   Cl_int, for the C–F cleavage / metabolic blocking question.

**Still unsearched:** semiconductor and electronics process fluids;
cosmetics; chrome plating mist suppressants; Tox21 nuclear receptor panels
filtered to the PFAS subset specifically; PFAS-specific aqueous solubility and
vapour pressure beyond Family E.

---

# GAP CLOSING ROUND 5

## E2. The Endo neutral-PFAS partition set — **the precise benchmark for his logKow and logKaw models**

This is the closest match in the whole catalogue to what Nate actually built,
and it matches his own stated constraint exactly.

*Improved prediction of PFAS partitioning with PPLFERs and QSPRs*, RSC
*Environ. Sci.: Processes Impacts* 26(11) 1986,
`https://pubs.rsc.org/em/article/26/11/1986/849425/`

- Uses **new experimental data from Endo 2023**, with **47 fully calibrated
  solutes, all of which meet the Gaines et al. definition of PFAS**, including
  FTOHs
- Solute descriptors in the Goss/Abraham poly-parameter linear free energy
  relationship (PPLFER) framework
- Used to predict **water solubility (S_W), vapour pressure (VP), and the
  octanol–water (K_OW), octanol–air (K_OA) and air–water (K_AW) partition
  ratios**
- **"The new experimental data are only for neutral PFAS, and the QSPRs are
  only applicable to neutral chemicals."** **VERIFIED**

**Why this is the one to open first for the partition models.** Nate's own
constraint on his DFT partition coefficients is that ions do not work and only
neutral-species logKow and logKaw should be benchmarked. The Endo set is
neutral-only PFAS, fully calibrated, with experimental partition ratios across
all the relevant phase pairs. It is a like-for-like comparison with a published
QSPR as the incumbent to beat — and PPLFER is a genuinely different and
respected framework, so beating it means something.

**Supporting experimental sets**
- **Knudsen effusion sublimation vapour pressures for 9 PFAS** — GenX ammonium
  salt, 8:2 FTOH, 10:2 FTOH and C6–C11 PFCAs, near-ambient temperature,
  relative standard uncertainty 0.05. *J. Chem. Eng. Data*, DOI
  `10.1021/acs.jced.9b00922`, open copy
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC7505237/` **VERIFIED.** Notable
  result: GenX ammonium salt has a vapour pressure comparable to the much
  heavier perfluoroundecanoic acid — a non-obvious data point a model should
  reproduce.
- **1,103 experimentally measured vapour-pressure data points for 42
  perfluorinated compounds at various temperatures** (measured values only,
  no estimates) **REPORTED**
- 2014 review: experimental data for **aqueous solubility, vapour pressure and
  CMC exist for only 10–35 compounds each**; improved QSPRs built on fluorine
  number, molar volume and total surface area. DOI `10.1016/j.envpol.2014.11.030`
  (`S0269749114004606`) **REPORTED**
- Gramatica QSPR for water solubility from experimental data on 20 PFCs,
  applied to predict 154 **REPORTED**
- **ITRC Table 4-1** notes multiple vapour-pressure values for PFCAs, FASEs and
  FTOHs but **very little measured data for PFSAs, fluorotelomer acids and
  perfluoroalkyl ethers** — so coverage is headgroup-biased
- ATSDR Toxicological Profile Chapter 4 gives per-compound tables (vapour
  pressure, Henry's law, log K_oc, pKa, water solubility), with pKa values
  mostly flagged "(estimated)"

**Verdict: this is the strongest validation target for the partition models,
and it needs no downstream endpoint at all.** 47 neutral PFAS, experimental,
published incumbent, matches his domain constraint.

## B8. Tox21 nuclear receptors — public data, but the actives are too sparse

*Use of Tox21 screening data to profile PFAS bioactivities on nuclear
receptors, cellular stress pathways and cytochrome P450 enzymes*, J. Hazard.
Mater., PubMed `38776814`, open copy
`https://pmc.ncbi.nlm.nih.gov/articles/PMC11181952/`

- Surveyed **more than 75 Tox21 assay endpoints** for PFAS
- **PFAS are enriched** relative to non-PFAS in assays targeting **CYP2C9,
  aromatase, antioxidant response element (ARE), ERα, RXR, PPARγ, PPARδ, and
  mitochondrial membrane potential** — a useful map of where to look
- Confirmed known PFAS targets: androgen receptor, constitutive androstane
  receptor, ERα, PPARα
- **Raw data is public:** `https://tripod.nih.gov/tox21/pubdata` **VERIFIED**

**But the actives are single digits per assay.** The ERα antagonist assay found
**four** PFAS actives (most potent PFDA, IC50 17.4 µM); the RXR agonist assay
**three**; the PPARγ antagonist assay **two**. And a 2020 review of
ToxCast/Tox21 found data for only **21 unique PFAS CASRNs** as of September
2019. That is not a regression target.

**Existing models to beat (on predicted, not measured, labels)**
- **NR-Toxpred**, *Prediction of the Interactions of a Large Number of PFAS with
  Ten Nuclear Receptors*, ES&T DOI `10.1021/acs.est.3c05974` — predicts **159
  PFAS as ERα antagonists and 55 as agonists (43 both), 149 AR actives (104
  antagonist, 33 agonist), 111 PPARγ actives**. **VERIFIED.** These are
  model predictions, so beating them means beating a model on its own
  predictions unless experimental validation is added.
- Endocrine Disruptome docking across **49 PFAS against 14 nuclear hormone
  receptors**; 25 PFAS showed high or moderately high binding probability to
  more than five receptors, with AR and mineralocorticoid receptor most
  implicated. Chemosphere `S0045653521038406` **VERIFIED**
- In silico plus experimental characterisation of PPAR isoform binding across a
  PFAS panel; 11.4% classified as moderate binders. *Int. J. Mol. Sci.* 26(7)
  2879 **REPORTED**

**Verdict:** excellent for *choosing which assay to care about* and for
compound selection. Too sparse in actives to serve as the primary endpoint.
The albumin binding set (65 PFAS, 46 bound, continuous K_a) is strictly better
as a binding target.

---

# Updated master-table additions

| # | endpoint | n (compounds) | existing model to beat | his key features | status | verdict |
|---|---|---|---|---|---|---|
| 43 | **Endo neutral-PFAS partition set** (S_W, VP, K_OW, K_OA, K_AW) | **47 neutral PFAS** | PPLFER + QSPR (2024) | **logKow, logKaw are the target** | VERIFIED | **best validation target for partition models** |
| 44 | PFAS sublimation vapour pressure (Knudsen) | 9 | — | logKaw | VERIFIED | small, high quality |
| 45 | PFC vapour pressure vs temperature | 42 compounds, 1,103 points | QSPRs on nF, molar volume, TSA | logKaw | REPORTED | decent n via temperature |
| 46 | Tox21 nuclear receptor actives | 21–49 tested; 2–4 actives per assay | NR-Toxpred (predicted labels) | logKow, dipole | VERIFIED | too sparse |

---

# Running total: 46 endpoints catalogued

**Families covered:** degradation and destruction · binding and bioactivity ·
application properties · environmental fate and treatment · direct property
validation · analytical identification · atmospheric fate · regulatory toxicity
values · in vitro hepatic and cellular · plant and crop uptake ·
consumer-product migration · aquatic ecotoxicity · membrane separation.

**Two things stand out from rounds 4 and 5, both of which bypass the
downstream-model problem entirely:**

1. **The Endo 47-compound neutral-PFAS partition set** is a direct, like-for-like
   benchmark for his logKow and logKaw models, with a published PPLFER/QSPR
   incumbent, restricted to neutral species exactly as his own models are.
2. **The ECOTOX PFAS subset** is an extraction job on a free download that could
   yield the largest PFAS-specific toxicity label set available, with ECOSAR's
   surfactant-class QSARs as the published baseline.

**Still unsearched:** semiconductor and electronics process fluids; cosmetics;
chrome plating mist suppressants; vapour intrusion (ITRC published a 2025 fact
sheet); PFAS in firefighter turnout gear and other occupational exposure
settings.

---

# ROUND 6 — prospector sweep + first row-counted verification

Prospector full write-up: `audit2/PROSPECTOR_FINDINGS.md` (1,248 lines, 21 areas,
each with an explicit SWEEP STATUS line).

**Important limitation on that report:** the prospector's environment had no
outbound network beyond search/fetch, so **it could not download or profile a
single data file.** Every compound count in it comes from reading prose or
metadata, never from counting rows. Treat its VERIFIED as "verified against the
source text".

## 22-REVISED. Membrane rejection — ROW-COUNTED from the actual source data

I cloned `https://github.com/17609858895/PFAS-membrane-rejection-validation`
and opened `05_Source_Data/es6c02287_si_002.xlsx`, sheet
`PFAS_literature_dataset_2b`. **These numbers are counted, not reported.**

```
total rows                2,517        (2,353 and 2,424 are post-filter counts)
unique PFAS                  37   <-- confirmed
unique studies               62
unique membranes            118
year range            2006-2025
single-PFAS rows          1,125
MIXTURE rows              1,392   <-- most of the data is mixtures
```

Structural families (unique compounds): PFCA 15 · PFSA 10 · PFECA 4 · FTSA 3 ·
Precursor 3 · FASA 2. **Six families, so K ≈ 6 at family level** — and the 25
PFCAs+PFSAs are homologous series, so effective K is near the family count.
MDE ≈ 45/√6 ≈ **18% of baseline error.**

**Two findings that change this entry's verdict, and neither is in the paper's
abstract:**

**1. The incumbent model already uses logP AND dipole.** The dataset carries
per-compound descriptor columns `logP`, `dipole_debye`, `polarizability`,
`pKa`, `volume`, `tpsa`, `total_partial_charge`. Availability across the 37
compounds: **dipole_debye 37/37, logP 31/37.** So Nate's two most relevant
features are *already in the baseline*. The achievable claim collapses to the
narrow substitution test — "my DFT logKow and dipole beat these estimates" —
exactly as it does for soil sorption.

**2. The label has a severe ceiling effect.** Rejection: mean 0.897, median
0.948, max 0.9999, and **2,450 of 2,517 rows sit above 0.50**. Almost all the
mass is pressed against 1.0. The authors evidently saw this — the workbook also
carries `Transmission` and `log(Transmission)` columns, which is the right
transform. Any work here must model log-transmission, not rejection.

**Revised verdict: downgrade.** Easiest data to obtain, but 37 compounds in 6
families, a ceiling-effect label, a membrane axis with 118 levels carrying most
of the variance, more mixture rows than single-compound rows, and an incumbent
that already contains both of his relevant descriptors.

**One caution for whoever reads the prospector report:** the column named `fn`
is **not** fluorinated carbon number — its values are head-group names
(carboxylic acid 15, sulfonic acid 14, ether 3, sulfonamide 3). Column
semantics in this workbook need reading from the `Column Descriptions` sheet.

## N1. Membrane–water and protein–water partition coefficients — 60 PFAS

Chen et al. 2025, ES&T, DOI `10.1021/acs.est.4c06734`, **CC-BY 4.0**. Open copy:
`https://www.concawe.eu/wp-content/uploads/chen-et-al-2025-deriving-membrane-water-and-protein-water-partition-coefficients-from-in-vitro-experiments-for-per-and.pdf`

- **60 compounds across ~7 head-group families** — PFCA, PFSA, telomer CA/SA,
  ether CA/SA, sulfonamides, diPAPs, fluorotelomer betaines — C4 to C16.
  Genuinely diverse rather than homologous, so K ≈ 7, MDE ≈ 17%.
- log K_membrane-water rises **0.36 ± 0.01 per CF2** (PFCAs) and 0.37 ± 0.02
  (PFSAs). Human serum albumin log K_A peaks at C6–C10.
- **The incumbent is a linear regression on fluorinated carbon number.** No
  logKow QSAR, no multi-descriptor QSAR published on this endpoint.
- **This is the most favourable combination anywhere in the catalogue: a
  diverse 60-compound set with a straight-line incumbent.** diPAPs, betaines
  and ethers are precisely what a line in nCF2 will miss.
- logKow central, dipole plausible secondary. BDE, gap, E_ox, E_red: no role.
- Partially supersedes entry #3 (albumin, 65 compiled compounds, SVR R² 0.854):
  same endpoint family, but one lab, one protocol, lower label noise, and a
  second property. **Status: VERIFIED against source text; row counts not yet
  confirmed.**

## N3. Oxidative defluorination deF%, sulfate radical vs hydroxyl radical

Liu et al. (Jinyong Liu group, UCR), ES&T 58(14):6415–6424, 2024, **PMID
38528735**. Open author version:
`https://cloudfront.escholarship.org/content/qt7935434d/qt7935434d.pdf`
(the bibliographic record omits the DOI — cite by PMID and volume/pages)

- ~13 structures: 6 Nafion-related PFESAs, TFA, 6:2 FTSA, 6:3 FTCA, and an n:3
  FTCA series n=1–6. K ≈ 5–6.
- deF% at 100:1 oxidant ratio — NBP-H 79.7% (SO4•−) vs 25.0% (HO•); NBP-COOH
  46.4% vs 2.8%; **6:2 FTSA reverses, 8.3% vs 54.2%**; NBP-F and 2+2 PFESA
  below 5% either way.
- **This is the oxidative twin of entry #1** (Bentel, reductive deF%, 34
  compounds). Pool them.
- Per-bond BDE central, and **the oxidant reversal between NBP-COOH and 6:2
  FTSA is a sharp, specific test of oxidation potential** — the most
  interesting single data point in the sweep.

## N2. Henry's law constant and vapour pressure benchmark — 30 PFAS

Robinson et al., *Groundwater Monit. Remediat.* 46(3):101–113, 2026, DOI
`10.1111/gwmr.70067`

- 30 PFAS across 7 subclasses, with **424 Henry's constant values and 585
  vapour-pressure values** — roughly 14 and 20 per compound. **The replicate
  spread is the point.**
- **80% of Henry's constant values meet EPA's vapour-intrusion screening
  criterion but only 34% of vapour-pressure values do** — so the regulatory
  answer flips depending which literature value you pick, and modelled values
  often disagree with experiment.
- **This gives him something rare: an empirical label-noise floor for logKaw**,
  against which his 0.598 MAE can be judged, plus a live regulatory ambiguity
  to resolve. **REPORTED only** — abstract read, not the paper. **Whether it
  ships a machine-readable SI is the one check that decides whether this is a
  dataset or just a citation.**
- Context: the ITRC December 2025 vapour-intrusion fact sheet tabulates no
  property values and states that no study has yet demonstrated
  subsurface-to-indoor-air PFAS transport.

## N4. EPA developmental neurotoxicity NAM battery — 160 PFAS, probably unusable

Carstens et al. 2023, *Chem. Res. Toxicol.* `10.1021/acs.chemrestox.2c00344`.
Data public at EPA ScienceHub DOI `10.23719/1528702`, R files on Clowder.
Four endpoints: proliferation, apoptosis, neurite outgrowth, network formation.

**Largest PFAS toxicity library found, with two EPA-stated caveats that may be
fatal.** Most PFAS were inactive or equivocal, so the label is heavily
censored. And analytical QC found many samples degraded — **some negatives may
be loss of parent compound, and some positives may be degradation products.**
The label noise is attached to chemical identity itself.

Mechanistically probably none of his features apply; logKow at best via
membrane partitioning. The prospector's wry aside is worth keeping: a BDE model
might predict *which samples degraded*, which would be a QC application rather
than a toxicity model.

## THE META-FINDING — in vivo apical toxicity is not testable, full stop

RSC scoping review of **358 PFAS toxicology studies, 2019–2023**, DOI
`10.1039/d5va00328h`, CC BY 3.0, **with a machine-readable XLSX SI.** Its
Table 3 gives distinct PFAS studied *in vivo* per endpoint:

```
carcinogenicity   3        neurotoxicity   10
renal             2        immunotoxicity  13
reproductive      8        hepatotoxicity  13
                           developmental   14
```

At K ≈ 2–3, MDE ≈ 26–32% of baseline error. **No in vivo apical toxicity
endpoint has enough distinct compounds to test a feature contribution.** That
XLSX is the fastest way to see per-endpoint coverage without re-reading 358
papers. **VERIFIED.**

## Honest negatives — recorded so nobody re-searches them

- **Immunotoxicity: the premise doesn't hold.** EPA's critical effect is
  **epidemiological** — vaccine antibody titre against serum concentration —
  not a structure endpoint, so there is nothing for a QSAR to learn. The best
  structure-resolved immunotox dataset in existence is 15 PFAS with relative
  potency factors for only 6, 9 and 10 compounds across three assays (*Front.
  Toxicol.* `10.3389/ftox.2024.1347965`; HFPO-TA most potent on RAG1/RAG2,
  PFDA 9.1 on IL-2; C4–C6 inactive, so usable n is smaller still). The in vivo
  gold-standard anti-SRBC IgM assay: **4 compounds.** No QSAR has ever been
  published here — no benchmark, because nobody has tried.
- **Genotoxicity and carcinogenicity: a clean publishable negative.** E_ox,
  E_red and gap are *exactly* the right physics for direct DNA reactivity, and
  PFAS simply are not electrophiles or genotoxins. The mechanism fits and the
  biology refuses.
- **Renal: thinnest area in the sweep.** Best in vitro set is 7 compounds
  (OAT4 Km/Vmax, CC BY, `10.1007/s00204-022-03428-6`) with a 3.3-fold total
  spread and the authors' own note of no correlation with human half-lives.
- **Lipid metabolism:** best in vitro set is 6 compounds, qPCR fold-change
  only, no EC50s.
- **Epigenetics and microbiome:** every study is 1–2 compounds with multi-omic
  readouts — the inverse of what a QSAR needs.
- **Thermal destruction — the frustrating one.** Mechanistically **the single
  best per-bond-BDE fit in the entire catalogue, better than entry #1**:
  pyrolysis initiation *is* weakest-bond homolysis. Best experimental work
  reaches **2 compounds** (PFPrA, PFBA; ES&T 2023, no activation energies, no
  BDEs). **No dataset to beat because no dataset exists** — a gap to claim in a
  proposal, not an endpoint to test.
- **Chrome plating, lubricants, ski wax, medical devices, turnout gear, paper
  kit test:** all the same failure mode as entry #34 — primary PFAS uses with
  formulation or polymer-level labels and no molecular dataset. OECD's own
  lubricants report says "very limited data available". Ski wax glide friction
  is unpublished industry data. Kit rating attaches to a coated sheet where
  coat weight dominates.
- **Immersion cooling and dielectric fluids:** eleven patents, no compilation.
  Dielectric constant ← dipole and breakdown ← gap would be an excellent fit,
  which makes data the binding constraint rather than mechanism.
- **Atmospheric deposition:** review only. Travel distance is *model output*,
  so training on it learns the model, not the world.
- **Foam fractionation:** mechanistically the strongest "his feature IS the
  mechanism" case among treatment technologies — PFBA forms **no foam at all**
  while PFOS reaches 90% unaided, i.e. threshold behaviour in interfacial
  activity — but the paper has **4 compounds** in the main text. Right move:
  reframe entry #7 (42 PFAS, purest logKaw test) as the foam-fractionation
  design tool, citing `10.1039/d5ew00440c` for engineering relevance.

## Smaller but real

- **Ion exchange** (partially closes entry #19). EPA 9-PFAS anion-exchange
  selectivity with a **direct XLSX download, no paywall**:
  `https://pasteur.epa.gov/uploads/10.23719/1529095/AEX_PFAS_figure_data_V1.xlsx`
  (DOI `10.23719/1529095`). Plus 10 PFAS × 4 resins, CC BY,
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC9961606` — 40 capacity values, but
  capacities are near-saturated (289–300 µg/g), so the usable spread is in the
  K1 kinetics (0.34–0.89) and competition effects (PFBA on WA10 drops
  233 → 67 µg/g with inorganic anions). **Dipole has a more defensible role
  here than almost anywhere else in the catalogue** — selectivity over sulfate
  and nitrate is head-group electrostatics, not logP.
- **Dermal permeation.** Ragnarsdóttir et al. 2024, *Environ. Int.*, CC BY-NC-ND.
  Claims 17 PFAS but **Table 1 lists only 16**, and Jss/Papp exist for only
  **8**. Incumbent is already logKow at **r = −0.82 to −0.99**. No headroom;
  value is as an external validation set and a human-relevant application
  story.
- **Sludge and biosolids.** 13 PFAS log Kd across aerobic, anaerobic and
  composting conditions, DOI `10.1039/D2EM00350C` (log Koc shown graphically
  only — a real obstacle). USGS New Hampshire soils and biosolids, **CC0**,
  DOI `10.5066/P9TKSM8S` (analyte count not on the landing page). **Novel
  framing worth attention: predict biosolids Kd from protein-binding and
  membrane-partition features (N1, entry #3) rather than from Koc** — the paper
  finds Kd correlates with proteins and lipids, not with measured
  hydrophobicity.
- **Semiconductor photoacid generators.** A real quantitative micro-dataset of
  ~5 PFAS anions: conjugate-acid pKa −11.4 to −13.6 on the DCE scale versus
  −20.2 for the non-PFAS alternative; optical density at 193 nm 0.93–1.11;
  dose-to-size 20–28 mJ/cm². **HOMO–LUMO gap → absorbance at the exposure
  wavelength is the most gap-dependent observable anywhere in this catalogue.**
  But nothing he has predicts superacid strength in that range.
  `https://semiconductors.org/wp-content/uploads/2023/06/FINAL-PAG-Case-Study.pdf`

## Areas the prospector calls exhausted

Immunotoxicity · carcinogenicity and genotoxicity · renal · lipid metabolism ·
epigenetics and microbiome · cosmetics (for endpoints) · chrome plating ·
atmospheric deposition at dataset level · thermal destruction for experimental
multi-compound data.

## Specific remaining leads it flagged

Highest value first: the **foam fractionation SI** (`10.1039/d5ew00440c`), pilot
paper PMC9112282 and three SLU Swedish reports that often carry per-compound
pilot data · **does `10.1111/gwmr.70067` ship a machine-readable SI** · the
**Bentel ES&T SI**, which is the actual dataset · **invitrodb for a PFAS H295R
steroidogenesis screen** (a 15-minute check, and the only route to making
reproductive toxicity testable) · **the PFAS analyte count in the USGS CC0
release** (the only CC0 partitioning dataset found) · profiling the **EPA DNT R
files** for how many of the 160 have non-censored potency · downloading the
**EPA ion-exchange XLSX** for the 9 compound identities · the **WMO/IPCC F-gas
radiative-efficiency appendix** as a machine-readable table · **Chapter 3 of the
OECD lubricants report** · the **Droge UvA membrane–water dataset** as an
independent second source for N1.

## Internal inconsistencies flagged rather than smoothed over

The dermal paper's 17-versus-16 compound count · Chen et al.'s C4–C16 versus
FC3–FC15/16 range · the Drexel paper's 13-versus-14 compound spike.

---

# ROUND 7 — AUDITOR CORRECTIONS. Read this before acting on any ranking above.

Full verdicts: `audit2/AUDITOR_VERDICTS.md` (609 lines). Downloads in
`audit2/dl/`. The auditor downloaded and row-counted files, so where it
contradicts an earlier entry, **the auditor wins.**

## 7.1 Corrections that change rankings

### #43 Endo/PPLFER — OVERSOLD. My "best validation target" claim was wrong.

The quotes were right and my inference from them was not. **"Fully calibrated"
means all five Abraham solute descriptors — not measured partition ratios.**

Endo 2023 (`10.1021/acs.est.3c07503`) measured **GC retention factors for 60
PFAS and logKow for nine**. **K_AW and K_OA were predicted, not measured.**

So as a logKow benchmark this is **9 experimental values**, and as a logKaw
benchmark it is **zero**. Licence CC BY-NC 3.0.

**The partition models still need a real experimental benchmark. This was not
it.** Direct property validation moves from "best validation target" to "keep
digging — and now urgent".

### #2 degradation kinetics — flip from "strong" to DO NOT PLAN A TEST

SI downloaded. **30 distinct PFAS**, and **PFOA 36.0% + PFOS 15.4% = 51% of all
records** (smallest share 0.4% implies ~250 records total). **The dataset is not
released** — no repository, no data file, no availability statement. R² 0.568 is
the best of 20 cells (XGB with all features was 0.449) and drops to 0.479 on a
looser applicability-domain threshold. **The RFECV feature set already includes
"Bandgap energy"**, and the abstract states that reaction type and initial
concentration mattered more than molecular features.

My own "Caution" paragraph in entry A2 was right and my headline verdict
ignored it.

### #1 Bentel — keep it first, but redesign the experiment

**Table 1 holds 30 deF% values, not 34** (34 is the paper's structure count;
PFdiCA n=5 and n=9 are N/A, contrary to my "PFdiCAs n=1–10"). Standard
deviations and DFT BDEs do check out, and the BDE numbers are useful
cross-checks for his own model: primary C–F 117.8–123.4, secondary 106.4–113.6,
α-CF2 adjacent to COO⁻ 106.5–107.3 versus 109.2–113.6 in FTCAs and PFSAs.

**But the deF% response is flat where I assumed spread**: the PFCA column sits
at 51–59% for n=2–10 and PFdiCA at 63–67%. **Effective clusters ~6–10, not
15–20.**

**Redesign:** a mechanism demonstration on the FTCA and PFSA thresholds and the
TFA anomaly — not a 30-point regression. The DFT level I quoted
(B3LYP-D3(BJ)/6-311+G(2d,2p)/SMD) **is not in the article text** — unverified.

### Family E — my inference was backwards

The 200,000 records and the global-beats-local result are verbatim correct
(JCIM 65(18):9469). But the same abstract also says **PFAS test MAE was 33%
higher than for all chemicals**, and **"most test set PFAS are outside the AD
when the model was generated without PFAS in the training set."**

That is an argument that **PFAS empirical labels are too scarce — the gap a DFT
model fills** — not a challenge to a DFT approach. I had it exactly inverted.

### SurfPro — the replacement-end hole is total, not partial

**Zero compounds below 4 fluorines.** Minimum is 4 F (2 compounds); 36 of 51
have ≥13 F. I wrote "one compound each at 1, 2 and 3 fluorines" — wrong.

### #22 membranes — counts confirmed, and the auditor found the same trap

Verified exactly: 2,424 / 37 / 112 / 61 filtered; 2,517 / 37 / 118 / 62 full
sheet. Independently flagged that the SI already ships `logP` and
`dipole_debye`. Additionally: **2,175 of 2,424 records are PFCA+PFSA
homologous series.**

## 7.2 The eight unknowns, resolved

| item | resolution |
|---|---|
| **hTTR Zenodo** | 391 rows, 315 raw names, **238 distinct compounds**; only **128 have a measured binding value**, **99 have the cross-assay relative potency**. Six assay technologies pooled (ANSA 215, FITC-T4 76, CALUX 60, RLBA 34, SPRB 5, ITC 1), 20 sources. **~83 of the 238 are fluorinated pesticides and drugs, not PFAS** — which is exactly his weak-coverage space. Does **not** cleanly outrank albumin: albumin's 65 are one method in one lab; hTTR's comparable subset is 99 across six methods. |
| **ACS Omega foam DB** | Reached via browser (ACS 403s everything else). **All five claims exact**: 71 structures with SMILES, 195 formulations, 126 surface-tension, 130 CMC, gasoline+heptane metrics. New: only **116 of 195 have SMILES**; **39 of 71 are silicone-containing**; it is a public ~200 of NRL's 310. **It also carries *Ceriodaphnia dubia* toxicity for 7 surfactants and an explicit finding that ECOSAR fails on these surfactants** — a named, citable weakness in the ecotox baseline. |
| **Water Research 284:123952** | **Could not resolve.** "More than 70 studies" confirmed; no compound count anywhere, no PMC copy, no Unpaywall, no data availability statement. Five routes tried. It is a methods-comparison review, not a released label table. Brusseau's free companion (PMC7856177) tabulates 5 PFAS. **Demote.** |
| **EPA Degitz thyroid** | Downloaded. **134 unique DTXSIDs, not 165** (~128 distinct structures once PFOA/PFOS/PFBS/PFHxS salt forms merge). 9 assays confirmed. Readout is **raw median/min/max % activity** at 6 single concentrations plus concentration-response (median 8 points) — **no AC50 or IC50 column in the released file.** Best coherent block: **84 compounds with full hTTR concentration-response.** |
| **Soil sorption** | Catalogue exact — "1,227 entries representative of 47 PFAS spanning 451 soil and sediment types across 47 studies", verbatim. SI file unreachable. From the families listed, effective **K is 12–15, below my ~20**. |
| **BECT degradation** | 30 PFAS, unreleased — see 7.1. |
| **PHYSPROP** | Ships only inside EPI Suite; **EPA's licence permits use but forbids derivative works** — a real problem for a platform. **Superseded by a much better find — see 7.3.** |
| **SurfPro2** | DOI `10.1039/d6dd00522e`. **1,651 compounds, 6,943 measurements, 331 sources, 9 methods, 5–65 °C. "Only 3.6% of the surfactants are fluorine-containing" → ~59 fluorinated** (vs v1's 51/1,503). **Licence is now CC BY 4.0, not CC BY-NC-SA — the NC risk I flagged is gone.** |

## 7.3 The best single find of the whole sweep — AtmVOCkin

**AtmVOCkin v2.1.0** — McGillen et al., *Earth Syst. Sci. Data* 12:1203,
DOI `10.25326/36`. Free .xls, **downloaded and row-counted by the auditor:**

```
5,056 records
1,421 compounds with OH rate constants — every one with SMILES/InChI
  289 fluorine-containing
  239 with >= 3 F
  121 with >= 6 F
plus Arrhenius A/B/n parameters and temperature ranges
covers HFCs, HFOs, HFEs, FTOHs, perfluoro acids and aldehydes
```

**289 fluorinated compounds with experimental OH rate constants, with
structures attached, free, machine-readable.** That is larger than every
PFAS-specific label set in this catalogue except the record-inflated ones, and
it is the **only endpoint where BDE *and* HOMO–LUMO gap are both governing
physics** — OH attacks by H-abstraction (C–H bond strength) and by addition
across double bonds (frontier orbitals).

**Atmospheric fate moves from "promising, needs a data pass" to the top of the
list.** The data pass is done.

## 7.4 Category calls

**Exhausted — stop searching:** degradation and destruction (12 sources; Bentel
is still the only released per-structure table and the best alternative has no
data) · binding and bioactivity (hTTR closed the last gap; ceiling is 65–130
compounds with continuous readouts) · application properties (both compiled
sources now fully characterised — **the gap is measurements, not literature**) ·
analytical identification (194 ions is the ceiling) · membrane separation (data
in hand, authors call it the largest) · consumer-product migration and textile
repellency · fluoropolymer permeability (correctly dropped) · regulatory
toxicity values.

**Keep digging:**
- **Atmospheric fate — promote** (289 fluorinated OH rate constants in hand;
  NIST Kinetics, IUPAC evaluations and the WMO Annex are three more sources)
- **Aquatic ecotoxicity** — the ECOTOX ∩ EPAPFASINV extraction is still undone,
  **and NRL has now published that ECOSAR fails on exactly this chemistry**,
  which hands him a named baseline weakness
- **Direct property validation** — more urgent after the Endo correction; if
  #43 yields only 9 experimental logKow, the partition models need another
  source entirely
- **Pharma and agrochemicals** — the hTTR file's 83 fluorinated drugs and
  pesticides are evidence that space is real and populated
- **Hoover et al.'s 24 PFAS / 1,380 binary mixtures** — the only route to
  four-figure n anywhere in this catalogue, reached only through a scoping
  review. Worth 30 minutes to check whether it is released.

**Unreachable, stated plainly:** Water Research 123952 (5 routes, paywalled,
no open copy) · the soil sorption SI file (5 routes; PMC proof-of-work +
reCAPTCHA, ACS 403) · AOPWIN's experimental OH database (needs an EPI Suite
install, superseded anyway) · Bentel SI Tables S1–S5. No CAPTCHA was attempted.

## 7.5 Operational notes

- **The sandbox cannot reach zenodo.org** (egress-blocked) but **Nate's Windows
  machine can.** Zenodo-hosted datasets have to be fetched on his side.
- **His `PFAS_Predict` conda env lacks `xlrd`**, so legacy `.xls` files fail
  there. AtmVOCkin is a `.xls` — parse it in the sandbox, or install xlrd.
- ACS hosts 403 everything except a real browser. PMC increasingly serves
  proof-of-work plus reCAPTCHA.

## 7.6 Held up exactly under audit

Albumin binding — every number including SVR R² 0.854, AUROC 0.936, 46 of 65
bound, K_a 0.03–4.17 mM⁻¹ · SurfPro v1 (all eight property counts recomputed
from the CSV) · soil sorption counts · membrane counts · ACS Omega counts.

---

# ROUND 8 — AtmVOCkin fluorinated subset, profiled from the rows

I staged the auditor's downloaded copy (`audit2/dl/AtmVOCkin-2.1.0.xls`) into
the sandbox and counted it myself. **These are row counts, not reported
figures.** Script logic is reproducible from this entry; the extracted subset is
at `/home/claude/atmvockin_F_OH.csv` in the sandbox (regenerate or ask me to
write it to the project folder).

**Workbook structure** — headers sit on row 4, not row 1. Sheets: `Compounds`
(1,668 × 79, with `Smiles`, `InChi`, `InChiKey`, `Mwt`, plus ~70 structural
count columns), `k-Data` (5,057 × 16: Rxn, C.no, Cmpd Name, Ref, Type, k(298),
Unc., A, B, n, Tlow, Thigh), `kT-Data` (2,898), `Refs` (902), `Names DB`
(6,116).

## Verified counts

```
OH-reaction rows, whole file          2,667   (2,660 with numeric k(298))
  of which fluorinated                  552 rows
  unique fluorinated compounds          289   <-- auditor's figure confirmed

compounds with >=  1 F                  289
compounds with >=  3 F                  239   <-- auditor's figure confirmed
compounds with >=  6 F                  121   <-- auditor's figure confirmed
compounds with >=  9 F                   48
compounds with >= 13 F                   19

k(298) across unique compounds, cm3 molecule-1 s-1
  min 1.00e-20   median 8.60e-14   max 3.50e-11
  log10 k:  mean -13.13,  SD 1.43,  range 9.5 orders of magnitude

Arrhenius parameters (unique fluorinated compounds)
  A, B, Tlow, Thigh present            180
  n (3-parameter form)                  25
```

By fluorine count, median k and within-band log10 spread:

| band | compounds | median k(298) | log10 spread |
|---|---|---|---|
| 1–2 F | 50 | 1.17e-13 | 5.8 |
| 3–5 F | 118 | 1.04e-13 | 9.5 |
| 6–8 F | 73 | 4.18e-14 | 4.9 |
| 9+ F | 48 | 8.65e-14 | 4.6 |

## Why this is the strongest endpoint in the catalogue

1. **289 compounds with experimental labels and SMILES attached.** Larger than
   every PFAS-specific label set here except the record-inflated ones, and the
   structures come with the data rather than needing to be matched in.
2. **Dynamic range is 9.5 orders of magnitude; SD of log10 k is 1.43.** For
   comparison, the LD50 target had SD 0.88 against an irreducible floor of
   0.243 — 28% of its own spread. A large spread is what makes a feature effect
   clear the detection floor.
3. **552 rows over 289 compounds means genuine replicates**, so the label-noise
   floor can be measured *from this dataset* rather than transplanted from
   another one. Transplanting a floor was a real defect in the LD50 work.
4. **180 compounds carry Arrhenius A, B and a temperature range**, so there is a
   second, harder target (temperature dependence, i.e. activation energy) on
   the same compounds.
5. **It is the only endpoint where BDE and HOMO–LUMO gap are both governing
   physics.** OH attacks by H-abstraction, set by C–H bond strength, and by
   addition across double bonds, set by frontier orbital energies. Every other
   entry in this catalogue exercises one feature at a time, usually logKow.
6. The chemistry is the F-gas replacement problem — HFCs being replaced by HFOs
   under the Kigali Amendment — which is structurally the same
   screen-the-replacement question as PFAS, with far better data.

## Caveats, stated honestly

- **My per-compound values are first-row-per-compound, not replicate means.**
  `drop_duplicates` on compound number keeps whichever row appeared first.
  Proper handling aggregates the 552 rows into per-compound means with a
  within-compound SD — which is also how the label-noise floor gets measured.
  Do that before any modelling.
- The `Type` column carries qualifiers including `<`, `~`, `?` and `X` —
  **censored and flagged values are mixed into the 5,056 records** and need
  filtering, the same trap as the ">5000 mg/kg" LD50 records.
- The 1–2 F band (50 compounds) is the replacement-like end and is the smallest.
  Within-band spread there is 5.8 orders, so it is not degenerate.
- Cluster count not yet computed. These are mostly small molecules across HFC,
  HFO, HFE, FTOH and perfluoro acid/aldehyde families, so expect more
  structural diversity than a homologous PFAS series — but it needs measuring,
  not assuming.
- Licence and citation: McGillen et al., *Earth Syst. Sci. Data* 12:1203,
  DOI `10.25326/36`. Confirm redistribution terms before shipping anything
  derived from it.

---

# ROUND 9 — spray coatings, adhesives, release liners, and H295R steroidogenesis

## Already covered, for the record

**Fire-fighting foams: done twice.** Entry C2 / #13 (ACS Omega
`10.1021/acsomega.5c01726`) plus the auditor's browser verification of all five
claims — 71 structures with SMILES, 195 formulations, 126 surface-tension, 130
CMC, gasoline and heptane suppression metrics; only 116 of 195 have SMILES; 39
of 71 are silicone-containing; it is a public ~200 of NRL's 310; it carries
*Ceriodaphnia dubia* toxicity for 7 surfactants **and an explicit published
finding that ECOSAR fails on these surfactants.** Plus entry #21 (foam
fractionation) and the active-learning competitor paper.

**Toxicity: broadly covered**, across entries #8, #10, #11, #12, #26–#31, #46,
B1–B8, H1–H2, plus the RSC 358-study meta-finding that no *in vivo* apical
endpoint has enough distinct compounds (carcinogenicity 3, renal 2,
reproductive 8, neuro 10, immuno 13, hepatotox 13, developmental 14).

## J1. Spray coatings, adhesives and release liners — NEGATIVE, category closed

Searched. **No molecular structure-property dataset exists.** Same failure mode
as entry #34 (textile repellency), and for the same reason: the measured
property attaches to a formulation or a cured polymer film, not to a molecule.

What is out there:
- **Fluorosilicone release liners**: release force in g/in versus **mol%
  fluorinated siloxane units** (compositions of 10–50 mol% release solvent-cast
  silicone PSAs; 30–50 mol% release curable PSAs at under 400 g/in). The
  independent variable is a *copolymer ratio*, not a structure. All in patents.
- **Fluoropolymer coating adhesion**: tensile adhesion, bounce counts, multi-pass
  scratch tests, friction coefficient — PTFE and PFA coatings, where the
  measured variable responds to **laser texturing, packing pressure, injection
  speed, melt and mould temperature**. Process parameters dominate entirely.
- **Spray products**: the Metropolitan Council IWPP inventory lists
  PFAS-containing products by name (3M Fluorinert, Fluorosurfactant FC-4430,
  Novec 1230 / 7100 / 7200 / 73DE / 7500, Super 77 spray adhesive) — a
  **product inventory, not structure-property data.**

**One genuinely useful item for the replacement side:** a non-fluorinated
octylsilane-modified amino-functional silicone textile finish reports **spray
rating 5/5 and AATCC 193 grade 7 after five ISO 105-C10 wash cycles, equalling
or outperforming the fluorinated control**, with ≤5% loss of water-vapour
permeability. *Polymers* 17(11) 1578, DOI `10.3390/polym17111578`. That is a
single-study replacement benchmark, not a dataset — but it is the kind of
head-to-head number the platform's application side will eventually be judged
against.

**SWEEP STATUS: exhausted.** Spray coatings, adhesives, release liners,
textiles and paper all collapse into one verdict — **primary PFAS uses with no
molecular endpoint.** Do not re-search any of them. If the platform needs an
application-side label here, it has to be commissioned, alongside short-chain
CMC and surface tension.

## J2. H295R steroidogenesis — a large generic assay with an unmeasured PFAS subset

**This is the second named extraction target, alongside ECOTOX**, and it is the
route the auditor flagged as the only way to make reproductive toxicity
testable.

The assay: **HT-H295R**, the ToxCast high-throughput adaptation of the
**OECD-validated TG 456** steroidogenesis assay in human adrenocortical
carcinoma cells. It quantifies **11 to 13 steroid hormones across the
biosynthesis pathway** — progestagens, corticosteroids, androgens, estrogens —
plus a viability readout.

Scale, from EPA's own records:
```
2,012 chemicals screened single-concentration   (some records say 2,060 / 2,086 samples)
  1,215 of 2,086 (58%) altered at least one hormone
  523 selected for 6-point concentration-response (0.003-100 uM)
  656 chemicals screened multi-concentration
  401 unique chemicals altered >= 1 hormone in concentration-response
  232 showed concentration-dependent effects on E2 and T
```
Sources: *Toxicol. Sci.* 150(2) 323; EPA records `dirEntryId=307726` and
`344574`; assay endpoint pages on Clowder (e.g. endpoint 2145
`CEETOX_H295R_OHPREG_noMTC`, 85 samples / 84 chemicals per block; endpoint 3162
testosterone). Data lands in **invitrodb**.

**Why it is worth the extraction:**
- **11 hormones measured per chemical in concentration-response** — a
  multivariate *continuous* readout, far better than the binary or
  sparse-positive labels that ruined the other ToxCast entries
- 2,012 chemicals screened means a PFAS subset almost certainly exists and has
  never been counted
- OECD-validated, so the labels are regulatory-grade

**What is unknown:** the PFAS compound count inside it. Neither search returned
it. The closest PFAS-relevant work is a downscaled 96-well TG 456 screen of
**24 persistent organic pollutants** (PFAS, OCPs, PCBs, PBDEs) finding small
but significant effects on estradiol or testosterone for **17 of 24**
(`10.1007/s10565-024-09902-4`) — too small and not PFAS-specific.

**Mechanistic honesty:** steroidogenesis disruption has no privileged link to
BDE, gap or the redox potentials. logKow matters for cellular uptake and
possibly for CYP interaction, and that is about it. So even if the subset is
large, this is a logKow test, not a showcase for his full feature set.

**SWEEP STATUS: more to find — specifically, the PFAS compound count in
invitrodb's HT-H295R endpoints.** That is a database query, not a literature
search.

## Extraction targets now standing at three

Ranked by expected payoff:

1. **ECOTOX ∩ EPAPFASINV** — free ASCII download, algae/Daphnia/fish endpoints,
   ECOSAR as the published baseline, **and NRL has now published that ECOSAR
   fails on PFAS surfactants.**
2. **invitrodb HT-H295R PFAS subset** — 11-hormone continuous
   concentration-response, OECD-validated, 2,012 chemicals screened.
3. **ChEMBL fluorinated subset** — human liver microsome stability and Cl_int,
   for the C–F cleavage and metabolic-blocking question.

All three are database queries against free downloads. Each would likely beat
anything further literature searching turns up, which is the auditor's point
about several categories now being exhausted.

---

# ROUND 10 — two more toxicity endpoints, and the extraction blocker

## K1. Placental and breast-milk transfer efficiency — a genuinely good toxicity endpoint

**Why this one is different from every other toxicity entry: the label is a
partition ratio between two biological compartments.** That is exactly what a
partition-coefficient model is for. And the published structure-property
relationship is **non-monotone**, which is where a simple descriptor fails and
a physically grounded one can win.

The meta-analysis: *The transplacental transfer efficiency of PFAS: a first
meta-analysis*, DOI `10.1080/10937404.2021.2009946`
- **20 studies with data on 19 compounds**, random-effects models (CMA v3.0)
- PFOS and PFOA appear in 37 studies; PFBS was the only compound that could not
  be included
- **"A curvilinear relationship was found with short and long chains of PFCAs
  exhibiting higher TTE than compounds with intermediate chain length."**
  A straight line in chain length cannot reproduce a U-shape. **This is the
  single clearest "simple descriptor provably insufficient" statement anywhere
  in this catalogue.**
- TTE depends on both chain length and functional group

Primary cohorts with per-compound ratios:
- **Shanghai Maternal-Child Pairs Cohort** — **16 PFAS** measured in maternal
  serum, cord serum **and breast milk** across **1,076 mother-child pairs**,
  giving *both* placental and breastfeeding transfer efficiencies, **plus
  binding abilities to transport proteins** in the same paper. Placental
  efficiencies exceed breastfeeding ones; transfer is structure-dependent in
  carbon chain length; 6:2 Cl-PFESA prominent.
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC11385757` **This is the best single
  source — two endpoints and the protein-binding mechanism in one dataset.**
- **Ronneby Mother-Child Cohort** (AFFF-contaminated drinking water) — 9 PFAS
  plus 3 PFOS isomers, 200–208 dyads. **Median TTE 0.68 for PFHxS, 0.33 for the
  n-PFOS isomer.** DOI `10.1038/s41370-025-00758-2`
- **16 PFAS across 102 mother-infant pairs** with maternal serum, cord serum and
  maternal/fetal placental surfaces. Average transfer efficiency **45%
  maternal-to-cord and 73% maternal-to-fetal-surface**, and **PFBS, PFBA, PFPeA
  and PFDoDA exceed 100%** — fetal concentrations equalling or surpassing
  maternal. ES&T 60(21) 14775; PubMed `41838848`
- A 23-compound study reports **sulfonic acids showing lower fetal transfer
  than carboxylic acids**
- Korean parent-infant triads, 62 women, with transfer rates regressed on
  pregnancy factors. `https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8309930/`

**His features:** logKow central (compartment partitioning), and protein
binding is the documented mechanism — which links this directly to entry #3
(albumin, 65 PFAS) and N1 (membrane–water and protein–water partition, 60
PFAS). **Those three endpoints share one mechanism and could be modelled
together**, which is the first time anything in this catalogue has offered
that.

**Honest limits:** 19–23 compounds across studies, dominated by PFCA and PFSA
homologous series, so K is probably 4–6 and the floor near 18–22%. Cohort
effects are large (the Ronneby and Shanghai numbers are not directly
comparable), so this wants a mixed-effects treatment with study as a random
effect, not pooled regression. And transfer ratios above 100% signal that the
ratio is not a clean equilibrium partition — something active or
concentration-dependent is happening.

**SWEEP STATUS: more to find** — specifically whether the Shanghai paper's SI
carries per-compound TTE tables with uncertainties, and whether the 2021
meta-analysis SI has the 19-compound pooled estimates machine-readably.

## K2. Mitochondrial toxicity — right mechanism, unusable n

PFAS act as mitochondrial uncouplers, and uncoupling depends on acid
dissociation plus lipophilicity — protonophore behaviour — so **pKa and logKow
are the governing physics**. The measurement exists and is standardised.

**Mito Tox Index (MTI)** — a standardised numerical scale quantifying
chemical-induced mitochondrial toxicity, derived from mitochondrial oxygen
consumption rate on the Agilent Seahorse XF platform. *Front. Toxicol.* DOI
`10.3389/ftox.2025.1582891`. The study evaluated **PFAS chain-length
contribution using PFCAs containing 3 to 10 carbons, chosen specifically "to
limit the variables to physical length and exclude other molecular
contributions"**, reporting per compound: **MTI_inhibition IC50 (mM),
MTI_uncoupling peak (mM), and Cell index AUC 48 h IC50**, over 50 µM to 2 mM.

**That is ~8 compounds in a single homologous series — K ≈ 1–2.** The authors
deliberately removed structural variation, which is exactly the opposite of
what a feature-contribution test needs.

Supporting: PFDA in isolated rat-liver mitochondria shows a **clearly biphasic
response**, with LEAK oxygen consumption rising near-linearly to about
87.5 µg/mL, consistent with partial uncoupling of electron transport from
oxidative phosphorylation. A wild-seabird study analysed 39 PFAS congeners (14
PFCAs, 9 PFSAs, 4 FTSs, 7 fluorosulfonamides, 5 substitutes) but as exposure
measurement, not dose-response.

**SWEEP STATUS: exhausted as an endpoint, retained as a mechanism note.**
Worth revisiting only if someone publishes MTI across head-group families
rather than one homologous series.

## The extraction blocker — sandbox cannot reach EPA

Tested directly:
```
https://cfpub.epa.gov/ecotox/         000  (no connection)
https://gaftp.epa.gov/ecotox/         000
https://comptox.epa.gov/dashboard/    000
```

The sandbox allowlist covers package registries and GitHub only. **So all three
extraction targets — ECOTOX, invitrodb HT-H295R, and anything on CompTox — have
to be fetched on Nate's Windows machine**, which the auditor confirmed can reach
these hosts (it successfully pulled from `pasteur.epa.gov`).

That makes each extraction a two-step job: download on his machine, then either
process there (noting his `PFAS_Predict` env lacks `xlrd` for legacy `.xls`) or
stage into the sandbox for processing. ChEMBL may be reachable via its API from
the sandbox — untested.

**Downloading to his machine needs his say-so, so these are queued rather than
run.**


---

## Round 11 — ECOTOX, extracted and measured

Status of this round: **VERIFIED**. Everything below comes from the ECOTOX
ASCII release downloaded on 2026-11-25 (`ecotox_ascii_12_15_2026.zip`,
137.4 MB, from `gaftp.epa.gov/ecotox/`) and counted on Nate's machine. No
figure here is quoted from an abstract. The scripts are
`10_ecotox_stage1.py` through `13_ecotox_quality.py`; the derived tables are
in `reports/`.

Why this round matters more than the ten before it: every previous entry was
a dataset of 19 to 289 compounds found in one paper's supporting information.
This is a single public release holding **872 fluorinated compounds that carry
uncensored numbers**, across dozens of endpoints and hundreds of species. It
is the first entry where the question stops being "is there enough data" and
becomes "which slice of it".

### What is in the release

| file | rows |
|---|---|
| chemicals.txt | 18,598 |
| tests.txt | 726,329 |
| results.txt | 1,259,012 |
| species.txt | 29,687 |

Two columns turned out to matter more than expected. `chemicals.txt` carries a
**DTXSID**, on 72.9% of entries, so compounds are resolvable to structures
without CompTox (which is unreachable from the sandbox). And `results.txt`
carries **bcf1_mean** — a bioconcentration factor, which is a partition
ratio, which puts it squarely in the territory your logKow model was built
for. That was not on my list when I started the download.

### How the fluorinated subset was identified, and why the count is a floor

ECOTOX ships no structures, so the first pass had to work from names, and
names mislead in both directions.

In one direction they overclaim. *Fluorene*, *fluoranthene* and *fluorescein*
all read as fluorinated and contain no fluorine whatsoever — they are named
for fluorescence. Thirty-six such entries were excluded by name.

In the other direction they hide the fluorine entirely. A large share of the
modern pesticide catalogue carries a CF3 group behind a trade name that never
mentions it: trifluralin, fipronil, flufenacet. The name pass cannot see
these.

So the name pass matched the substituent prefix `fluoro`, the explicit PFAS
vocabulary, and nothing else. It is deliberately a floor:

- **1,379** organofluorine compounds in the chemical dictionary
- **946** of those actually have test records
- **872** have at least one uncensored number
- 37 inorganic fluoride salts, counted separately and set aside

Treat every count in this round as "at least this much". Stage 3
(`12_ecotox_smiles.py`) is resolving CAS numbers to structures through
PubChem so that fluorine can be counted from the molecule rather than the
name; expect the real number to be higher.

A second undercount, for a different reason. Restricting to a common mass-per-
volume scale leaves 48,241 records over 442 compounds. But the single
commonest unit among the interpolated endpoints is **µM** (3,859 records,
ahead of mg/L at 2,741), and converting it needs a molecular weight. Stage 3
fetches molecular weights alongside the structures, so this slice will also
grow.

### The censoring problem, handled

4,968 concentration records carry an inequality operator — `>1000`, `<0.1`.
These are not measurements. They are statements about where the experiment
ran out of range, and a regression that treats them as values learns the
experimental design rather than the chemistry. All were dropped. This is the
same decision made on the LD50 set, where censoring removed 4,279 of 13,485
records.

### The finding that should change the plan: measured label noise

ECOTOX contains enough repeated measurements to measure its own noise floor
rather than assume one. Where the same compound was tested on the same species
for the same endpoint more than once, the spread across those repeats is
irreducible — no model can predict it, because the experiments disagree with
each other. Pooled within-group standard deviation, converted to a mean
absolute deviation by σ√(2/π):

| slice | replicate groups | pooled SD | irreducible MAE |
|---|---|---|---|
| all interpolated endpoints | 1,053 | 0.634 | **0.506** |
| all threshold endpoints | 2,666 | 1.000 | **0.798** |
| LC50 | 516 | 0.656 | 0.524 |
| EC50 | 362 | 0.501 | 0.400 |
| NOEC | 836 | 0.990 | 0.790 |
| pooled acute fish LC50 | 188 | 0.509 | **0.406** |
| BCF | 155 | 0.489 | **0.390** |
| AC50 | — | no repeats | — |

All in log10 units.

Set this against the LD50 dataset, whose floor was **0.243**. ECOTOX aquatic
data is roughly **twice as noisy**. That is the bad news, and it is worth
stating plainly before anything else.

The good news is that noise floor is not what killed the LD50 test. What
killed it was headroom. On the pooled fish LC50 set the label spread is
SD 1.37, so predicting the mean for everything gives an MAE of about
1.37 × √(2/π) = **1.093**. The floor is **0.406**. The entire budget available
to all features combined is therefore 1.093 − 0.406 = **0.687 log units, about
63% of the mean-prediction error**.

That is the number to compare against LD50, where the expected effect of the
DFT features was 1–6% of baseline MAE and sat on the detection floor at any
realistic cluster count. Here, with 165 compounds over 206 studies, a
structural clustering plausibly yields K ≈ 40–60 independent units, so by the
empirical calibration MDE% ≈ 45/√K the minimum detectable effect is **6–7%**.
A 63% budget against a 7% detection threshold is a test that can actually
return an answer. It does not promise the features will help. It promises we
will find out.

### The endpoint distinction that has to be made

ECOTOX endpoints are not interchangeable, and pooling them would be a quiet
error.

**LC50, EC50, AC50, IC50** are interpolated potency values: you fit the
dose-response curve and read off the concentration at half effect. They are
properties of the chemical.

**NOEC, LOEC, NOEL, LOEL** are not. The NOEC is the highest concentration at
which nobody observed an effect — which pins it to whichever concentrations
the experimenter chose. Widen the dose spacing and the NOEC moves while the
chemical stays put. This is why the threshold endpoints are simultaneously the
largest cells in the dataset and the worst targets: their measured noise floor
is 0.798 log units against 0.506 for the interpolated ones.

The practical consequence: the 220-compound NOEC × zebrafish cell found in
stage 2 is **not** the best target here despite being the biggest. Report
these families apart and prefer the interpolated ones.

### L1 — Pooled acute fish LC50 *(the recommended ECOTOX target)*

- **Compounds** 165 · **records** 1,546 · **species** 62 · **studies** 206
- **Label** log10 LC50 in mg/L, range −4.54 to 4.18, SD 1.37
- **Noise floor** 0.406 log units, measured from 188 replicate groups
- **Headroom** 63% of mean-prediction MAE
- **Licence** public domain (US EPA)
- **Existing model** ECOSAR, EPA's own regulatory QSAR, is a
  class-based log Kow regression. It is the incumbent to beat and it is a
  *linear fit on one descriptor within a chemical class* — the same shape of
  incumbent as the Chen membrane model (N1), which is the other most
  favourable entry in this catalogue.
- **Which features are central** logKow directly. Acute narcosis in fish is a
  partitioning phenomenon, which is precisely what ECOSAR's logKow regression
  encodes. The argument for the DFT features is that PFAS break the
  assumption: they are surfactants that bind proteins rather than dissolving
  into lipid, so a lipid-partition descriptor is working outside its domain.
  Dipole moment and the HOMO–LUMO gap carry information a partition
  coefficient cannot.
- **Why this one** pooling across 62 fish species buys 165 compounds where the
  best single species (rainbow trout) gives 78. The cost is a species term;
  the measured floor of 0.406 — *lower* than the single-species LC50 floor of
  0.524 — suggests the pooling does not add as much noise as it removes by
  averaging.
- **Status** VERIFIED, counted locally.

### L2 — ECOTOX bioconcentration factor *(the best mechanistic fit)*

- **Compounds** 85 harmonised (109 before unit harmonisation) · **records**
  1,255 of 1,946 · **species** 83
- **Label** log10 BCF (L/kg), SD 1.49
- **Noise floor** 0.390 log units, from 155 replicate groups
- **Licence** public domain
- **Caveat, flagged** the harmonised range runs to 8.31 log units — a BCF of
  2×10⁸, which is physically impossible and marks at least one unit or
  data-entry error that survived harmonisation. Needs outlier screening before
  use. Units arrived as a mess: L/kg (1,093), RA (645, a relative-activity code
  that is not a BCF and was dropped), ml/g, L/g, g/ml, L/mg.
- **Which features are central** logKow, and this is the single cleanest
  "simple descriptor provably insufficient" case in the whole catalogue. BCF
  is conventionally *predicted from logKow* — that is the textbook regression.
  For PFAS it is known to fail, because bioconcentration is driven by binding
  to serum albumin and liver fatty-acid-binding proteins rather than by
  lipid partitioning. So the incumbent descriptor is both the obvious one and
  the demonstrably wrong one.
- **Mechanistic family** this sits with albumin binding (65 PFAS), the Chen
  membrane–water/protein–water set (60 PFAS), placental and breast-milk
  transfer (19–23), and brain-to-serum ratio (L4 below). Five entries, all
  biological partition ratios, all with the same incumbent and the same known
  failure mode. That is a coherent paper rather than five scattered tests.
- **Status** VERIFIED, counted locally.

### L3 — Other interpolated cells worth keeping

Ranked by compounds, restricted to interpolated endpoints, ≥30 compounds:

| endpoint | species | compounds | records | studies | log spread |
|---|---|---|---|---|---|
| EC50 | Green algae (*R. subcapitata*) | 120 | 287 | 60 | 7.43 |
| EC50 | Water flea (*D. magna*) | 109 | 312 | 68 | 8.44 |
| LC50 | Rainbow trout | 78 | 359 | 34 | 7.82 |
| LC50 | Bluegill | 64 | 176 | 20 | 8.72 |
| LC50 | Opossum shrimp | 57 | 73 | 8 | 7.78 |
| EC50 | Duckweed | 51 | 101 | 7 | 8.54 |
| LC50 | Fathead minnow | 49 | 92 | 34 | 7.72 |
| EC50 | Diatom | 46 | 93 | 11 | 7.38 |
| LC50 | Zebra danio | 42 | 197 | 74 | 8.60 |

Pooled aquatic invertebrate EC50: **127 compounds, 685 records, 82 species,
113 studies** — the second-largest pooled target after fish LC50.

Note the study counts. Opossum shrimp LC50 has 57 compounds from **8**
studies; duckweed EC50 has 51 from **7**. Compounds are independent but
laboratories are not, and an effect that rides on one lab's methodology will
not survive. Prefer cells where both counts are high: green algae EC50 (120
compounds / 60 studies) and *D. magna* EC50 (109 / 68) are the best on that
test.

### L3b — The high-throughput zebrafish screen, noted and set aside

AC50 / AC10 / AC20 / AC05 / AC1std / ACC / BMD10 on *Danio rerio*: 63–103
compounds each, 2 species, and — decisively — **no repeated measurements
anywhere in the set**. That signature means a single-source high-throughput
developmental screen. The consistency is attractive and the absence of repeats
means its noise floor cannot be measured from within the data, so an MDE
cannot be calibrated the way it can everywhere else. Keep as a secondary
target; do not lead with it.

### L3c — The regulatory submission packets, flagged as traps

Several large-looking threshold cells come from one or two studies:
Northern bobwhite quail NOEL (85 compounds, **1** study), mallard duck NOEL
(79, 2), rainbow trout NOEL (73, **1**), American oyster NOEL (50, **1**),
blue-green algae NOEL (38, **1**). These are pesticide registration packets —
one submission, many compounds, one laboratory, one protocol. They look like
85 independent observations and behave like one. Any cluster-level bootstrap
will show this immediately; the point of recording it here is so nobody is
surprised.

### L4 — Blood–brain and blood–CSF partition *(from the Round 10 search, now recorded)*

- **ES&T `10.1021/acs.est.4c09458`**, "Number of Carbons Is a Critical
  Parameter for Accumulation of PFAS in the Human Brain": 43 PFAS analysed in
  paired postmortem human brain and serum; 5 detected in **all** paired
  samples, 11 in all serum, 7 in all brain. Reports brain-to-serum
  concentration ratios. Also includes a **partitioning experiment in
  PFAS-fortified animal brain versus water** — that is a direct partition
  coefficient measurement, not an in vivo ratio, and is the cleaner label of
  the two.
- **Blood–CSF barrier**, PubMed `30362723`: 223 matched serum/CSF pairs,
  21 target analytes; PFOA, PFOS and 6:2 Cl-PFESA dominant, together 79% of
  serum burden. Defines R_PFAS as the brain-tissue-to-plasma concentration
  ratio.
- **Environ. Int. 187:108719** gives BBB transmission efficiency for **four**
  PFAS only. A Danish autopsy study (Nielsen et al. 2024) gives organ-to-blood
  ratios for four (PFOA, PFNA, PFHxS, PFOS).
- **Which features are central** logKow, as with every entry in the partition
  family. The title is the finding: carbon number is the critical parameter,
  which is the chain-length incumbent again.
- **Verdict** compound counts are small — 4 to 43, with only 5–11 measured
  reliably in all samples. Too small to train on alone. Its value is as
  **external validation** for a partition model trained on the larger sets
  (L2, N1, albumin), and as corroboration that the partition family shares one
  mechanism. Do not plan a standalone test.
- **Status** REPORTED from abstracts; the SI has not been pulled.

### Side acquisition

`AEX_PFAS_figure_data_V1.xlsx`, 20.5 MB, EPA anion-exchange PFAS selectivity
data (`10.23719/1529095`), downloaded from `pasteur.epa.gov` and not yet
opened. This was one of the outstanding leads from Round 8. Ion-exchange
selectivity is a treatment-technology endpoint, so it belongs with the
sorption and foam-fractionation entries rather than the toxicology ones.
Contents unexamined — do not count it as data until it has been read.

### What this round changes about the ranking

Before this round the catalogue's best entries were AtmVOCkin (289 fluorinated
compounds, atmospheric OH rate constants, the only endpoint where BDE *and*
the HOMO–LUMO gap both govern) and the Chen membrane set (60 PFAS against a
linear chain-length incumbent).

ECOTOX does not displace AtmVOCkin, which remains the only entry where the BDE
model — the strongest of the seven — is mechanistically load-bearing. What it
adds is the first endpoint family that is simultaneously large, public,
replicated enough to measure its own noise, and sitting against a published
single-descriptor incumbent that is known to fail on PFAS for a stated
physical reason.

Three targets now stand out, and they are complementary rather than competing:

1. **AtmVOCkin OH rate constants** — tests the BDE model, 289 compounds.
2. **ECOTOX BCF + the partition family** — tests the logKow model against an
   incumbent that provably fails, 85 compounds locally plus four corroborating
   datasets.
3. **Pooled acute fish LC50** — the largest single well-characterised cell at
   165 compounds, with 63% headroom and a measured floor.


---

## Round 12 — The thyroid axis, and the cleanest target in the catalogue

Status: **VERIFIED**. Counted locally from
`degitz_thyroid.xlsx` (`Degitz_Thyroid_PFAS screening_230203.xlsx`, EPA) and
from the Zenodo hTTR compilation pulled in this round. Scripts
`14_open_three.py` through `18_degitz_corrected.py`.

This round found the dataset that should probably be tested first, and it was
sitting in the download folder already.

### M1 — Degitz thyroid screen: nine targets, not one

The literature describes this file as "the largest PFAS-transthyretin binding
dataset available". That undersells it. It is a **nine-target screen across
the thyroid axis**, and the other eight targets appear to be going unused.

| target | what it is | screened | with a fitted EC50 | replicate range |
|---|---|---|---|---|
| **hTTR** | transthyretin, T4 transport | 134 | **75** | **3.9 pts** |
| hTBG | thyroxine-binding globulin | 133 | 7 | 6.5 |
| hDIO1 | deiodinase 1 | 130 | 17 | 17.6 |
| hDIO2 | deiodinase 2 | 130 | 14 | 12.1 |
| hDIO3 | deiodinase 3 | 130 | 10 | 16.7 |
| hIYD | iodotyrosine deiodinase | 130 | 10 | 17.6 |
| hTPO | thyroid peroxidase | 130 | 3 | 11.4 |
| xDIO3 | *Xenopus* deiodinase 3 | 130 | 12 | 15.6 |
| xIYD | *Xenopus* iodotyrosine deiodinase | 130 | 6 | 16.2 |

Identifiers: **DTXSID and CASRN on every row**, so structures resolve cleanly.
Licence: US EPA, public domain.

### Why hTTR is the best regression target found so far

- **75 compounds** with an EC50 located by interpolation between real
  measured points — not extrapolated, not read off someone else's curve fit.
- **12 concentrations per compound**, spanning 0.00465 to 150 µM — four and a
  half orders of magnitude.
- EC50 values span **3.16 orders of magnitude** (0.083 to 120 µM), SD of
  log10 EC50 = **0.802**. Wide dynamic range.
- Hill slope median **45.4 activity points per decade** (IQR 33–56). Steep,
  well-defined transitions.
- **Fluorination spread from 1 to 14 fluorinated carbons**, with real
  representation at the short end. This is the first entry that properly
  covers the replacement range you flagged as non-negotiable.

### The noise floor, and why it changes the arithmetic

The file reports Median, Min and Max % activity at every point, so replicates
were run and summarised. The min-to-max spread is a direct read on measurement
precision, and for hTTR it is **3.94 activity points on average** — against
12 to 18 for the deiodinases. It is by far the tightest assay in the file.

Propagating that through the curve: a replicate spread of 3.94 points implies
a standard deviation of 2.33 points (taking n=3 replicates, via the
control-chart constant d2 = 1.693), and at 45.4 points per decade that is
**0.051 log units of EC50 uncertainty**, or an irreducible MAE of
**0.041 log units**.

| dataset | measured MAE floor |
|---|---|
| **Degitz hTTR** | **0.041** |
| LD50, your own set | 0.243 |
| ECOTOX BCF | 0.390 |
| ECOTOX EC50 | 0.400 |
| ECOTOX pooled fish LC50 | 0.406 |
| ECOTOX NOEC | 0.790 |

Six times cleaner than the LD50 set, ten times cleaner than ECOTOX.

Set against a label SD of 0.802 — a mean-prediction MAE of 0.640 — the noise
accounts for **6.4% of the signal**. On this endpoint, essentially the whole
gap between a trained model and a perfect one is real chemistry rather than
measurement error.

**Say precisely what that does and does not mean.** The 93.6% figure is
headroom above the *trivial* baseline of predicting the mean. A real baseline
— Morgan fingerprints plus RDKit descriptors — will already capture a good
share of it, and the honest test remains `trained baseline` versus
`baseline + DFT features`, with the `fpc6` fingerprint-PCA control standing
to catch laundered fingerprint information. What the low floor buys is that
whatever gap remains above the baseline is *available to be won*. On LD50 the
floor consumed most of that gap before any feature got a chance; here it
consumes 6%.

For scale: at 75 compounds a structural clustering plausibly gives K ≈ 20–30,
so by MDE% ≈ 45/√K the minimum detectable effect is **8–10%** of baseline MAE,
about 0.055 log units. The available headroom is 0.599. Ten times the
detection threshold.

### Which of your features have a claim here, and why

TTR binding is competitive displacement of thyroxine from a binding channel.
The channel accepts an anionic head group and a hydrophobic tail, which makes
this a partitioning-plus-electrostatics problem:

- **logKow** — the tail. Directly relevant.
- **dipole moment** — head-group electrostatics in the binding channel. This
  is the first endpoint in the catalogue where the dipole model has a
  mechanistic claim rather than a hopeful one.
- **HOMO–LUMO gap** — polarisability of the head group.
- **BDE** — no claim. Nothing here breaks a bond.

The incumbent is the thing to notice. Almost every published PFAS–TTR QSAR is
built on **Weiss et al.'s 24 compounds**, and the models are multilinear
regressions on simple descriptors with chain length doing most of the work.
A 75-compound set with fitted curves and a 0.041 floor against a 24-compound
multilinear incumbent is the most favourable matchup in this document.

Supporting fact from the QSAR literature (`10.3390/toxics13070590`): of the
PFAS screened, **49 bind hTTR more strongly than T4 itself**, the natural
ligand. The effect is large, not marginal.

### M1b — The deiodinases: mechanistically the best fit, statistically the worst

This needs stating plainly because it is the one disappointment of the round.

Deiodination is **reductive** carbon–halogen bond chemistry at a selenocysteine
site. Of every endpoint in this catalogue, inhibition of DIO1/2/3 and IYD is
the one where your **reduction potential** model (R² 0.658) and the
HOMO–LUMO gap have the strongest *a priori* mechanistic claim. Those two
models have had no home anywhere else in twelve rounds of searching.

And the data will not carry a test. hDIO1 gives 17 compounds with a fitted
EC50, hDIO2 14, xDIO3 12, hDIO3 10, hIYD 10, xIYD 6, hTPO 3. Replicate ranges
of 12–18 activity points, four to five times worse than hTTR.

Pooling the six iodide-releasing selenoenzymes (hDIO1/2/3, xDIO3, hIYD, xIYD)
as one mechanism with an enzyme term would gather roughly 21 distinct
compounds. That is below the 30–50 needed even in the favourable regime where
a DFT quantity is rate-determining.

**Verdict: do not plan a confirmatory test. Run it as exploratory only**, and
report it as a mechanistic observation rather than a result. If the redox
models are ever to be validated, this says the data has to be generated, not
found. Worth knowing that the assay exists and is published — a 60-compound
extension of this screen would be a genuinely valuable experiment for someone
with a plate reader.

### M2 — Zenodo hTTR literature compilation

- `10.5281/zenodo.17279729`, 38 kB, downloaded.
- **391 rows, 315 distinct compound names, 20 references, 6 assay types.**
- 240 rows carry a compound binding value; 185 carry a relative potency (RP).
- Assays include TTR-TRβ CALUX, radioligand binding (RLBA) and FITC-T4
  displacement.
- **Caveats, and they are serious.** Identifiers are *names only* — no CAS, no
  SMILES, no DTXSID — so every compound needs name resolution, which is far
  less reliable than CAS. The six assay types are not interconvertible; the
  literature explicitly notes RLBA is no longer considered as suitable as
  fluorescence displacement. And 20 references means **K = 20 independent
  study clusters**, not 391 — so the usable statistical power is far below the
  row count suggests.
- **Use** as an external validation set for a model trained on Degitz, after
  restricting to one assay type. Not as a training set, and not pooled with
  Degitz.

### M3 — Anion-exchange selectivity: a hard negative, recorded

`AEX_PFAS_figure_data_V1.xlsx` (20.5 MB, `10.23719/1529095`) was pulled and
opened. 34 sheets of figure data. The relevant one is `figure_05`, which
carries columns named `selectivity` and `chain_length` side by side.

It covers **nine compounds**: PFBA, PFBS, GenX, PFHxA, PFHxS, PFOA, PFNA,
PFOS, PFDA. Three resins (CalRes 2304, Purofine PFA694E, PSR2 Plus Cl), three
classes (PFCA, PFSA, ether), chain lengths 4 to 10.

Selectivity spans 236 to 4.9 × 10⁶ — four and a half orders of magnitude — and
is almost perfectly log-linear in chain length within class:

| class | C4 | C6 | C8 | C9 | C10 |
|---|---|---|---|---|---|
| PFCA | 2.4e2 | 1.7e3 | 1.3e4 | 4.3e4 | 2.7e5 |
| PFSA | 1.6e4 | 1.8e5 | 4.9e6 | — | — |
| ether | — | 2.4e3 | — | — | — |

**Verdict: do not plan a test.** Nine compounds, and the single-descriptor
incumbent is not failing — it is working almost exactly. This is the clearest
case in the catalogue of an endpoint where chain length genuinely suffices.
Worth recording for exactly that reason: it is the control case that shows the
"simple descriptor insufficient" argument is a real, falsifiable claim rather
than a universal one.

The other 33 sheets are breakthrough curves, counter-ion balances and model
residuals — treatment-process data, keyed to resins and water matrices rather
than to molecular structure. No molecular dataset there.

### Where the ranking stands after twelve rounds

Four targets, each testing a different model, each against a named incumbent:

| rank | endpoint | n | floor | model tested | incumbent |
|---|---|---|---|---|---|
| 1 | **Degitz hTTR binding** | 75 | **0.041** | logKow, dipole | multilinear on 24 cmpds |
| 2 | **AtmVOCkin OH rate constants** | 289 | not yet measured | **BDE**, HOMO–LUMO | SAR / group additivity |
| 3 | **Partition family** (BCF 85, membrane 60, albumin 65, placental 19–23, brain/serum) | ~85 + 4 corroborating | 0.390 | logKow | chain length, log Kow |
| 4 | **Pooled acute fish LC50** | 165 | 0.406 | logKow | ECOSAR class regression |

They are complementary rather than competing: BDE is only load-bearing in #2,
the dipole only in #1, logKow in #3 and #4. Between them, five of your seven
models get a test. The two that do not — oxidation and reduction potential —
have one mechanistically ideal home (M1b, the deiodinases) and it is too small
to use.


---

## Round 13 — Structures resolved, and the fluorination range answered

Status: **VERIFIED** for the structure work (counted locally, script
`19_ecotox_structures.py`); **VERIFIED** for PPARα (file downloaded and read);
**REPORTED** for the foam and CMC entries.

### N1 — The ECOTOX fluorinated set, counted from molecules

872 ECOTOX compounds with uncensored data were resolved through PubChem by
CAS. **827 resolved (94.8%)**; the 45 failures were PubChem 404s, not
malformed requests. All 827 parsed in RDKit.

**The name pass was almost perfectly precise.** Of 827 structures, **826
carry at least one fluorine** — a single false match in the whole set. The
deliberately conservative matching rule (the substituent prefix `fluoro` plus
the explicit PFAS vocabulary, minus the fluorescence words) cost us nothing in
precision.

State the limit of that check honestly: it tests for false *positives* among
compounds we matched. It cannot find the compounds the name pass never flagged
— the trifluoromethyl agrochemicals hiding behind trade names. Finding those
means resolving all 18,598 ECOTOX chemicals, a separate and much longer job.
So 872 remains a floor, and the floor is clean.

**Applying the OECD 2021 definition** (at least one fully fluorinated CF2 or
CF3 carbon, bearing no hydrogen and no other halogen):

- **592 are OECD PFAS** (71.6%)
- **234 are fluorinated but not OECD PFAS** — the partially fluorinated
  replacement space

### The distribution that matters

| fluorine atoms | compounds |
|---|---|
| 1 | 127 |
| 2 | 60 |
| 3 | **211** |
| 4–5 | 78 |
| 6–9 | 152 |
| 10–13 | 76 |
| 14–17 | 84 |
| 18–25 | 26 |
| 26+ | 12 |

**398 compounds carry one to three fluorines. 79 carry seventeen or more.**

That peak at three fluorines is the trifluoromethyl group — the single most
common fluorine motif in agrochemicals and pharmaceuticals, and precisely the
chemistry a PFAS replacement is likely to use.

This is the direct answer to the constraint you raised when I wrongly wrote
the LD50 set off: *"My platform will screen PFAS and PFAS replacements. PFAS
replacements may only have a single F atom on them. We are interested in
getting both right."* The LD50 set could not serve that. ECOTOX can. It holds
398 compounds at the replacement end and 79 at the legacy end, with toxicity
data on all of them.

### Spread inside each candidate target

| target | structures | OECD PFAS | fluorinated non-PFAS | median F | F range | 1–3 F | 4–9 F | 10–16 F | 17+ F |
|---|---|---|---|---|---|---|---|---|---|
| pooled acute fish LC50 | 164 / 165 | 116 | 48 | 3 | 1–34 | 96 | 43 | 13 | 12 |
| EC50 *D. magna* | 112 / 112 | 78 | 34 | 3 | 1–21 | 69 | 20 | 11 | 12 |
| EC50 green algae | 121 / 122 | 86 | 35 | 3 | 1–21 | 77 | 25 | 12 | 7 |
| **BCF (harmonised)** | **85 / 85** | **79** | **6** | **11** | **1–34** | **21** | **20** | **21** | **23** |

Structure coverage is 99–100% on every one of them, so no target loses
compounds to unresolvable identifiers.

Two things worth drawing out.

The three aquatic toxicity sets are **replacement-weighted**: median 3
fluorines, with 60–65% of compounds at the short end. They test whether the
features work on the chemistry that replacements are actually made of.

**BCF is the opposite and is the better-balanced set.** Median 11 fluorines,
79 of 85 are true OECD PFAS, and the four bins hold 21 / 20 / 21 / 23
compounds — a near-uniform spread from one fluorine to thirty-four. For
testing a feature across the fluorination range rather than at one end of it,
that is the best-conditioned set in the catalogue. It is also the endpoint
where logKow is the published incumbent and is known to fail on PFAS. Those
two facts together move BCF up.

### N2 — PPARα activation: a hard negative, counted

Downloaded `ppar_alpha_pfas.zip` (0.28 MB) from `data.cdc.gov/d/c4p6-t338`,
public access, the dataset behind "Differential Activation of Peroxisome
Proliferator-Activated Receptor Alpha by PFAS". Read in full.

PFAS activating PPARα is canonical, so this looked promising. It is not
usable:

- **16 compounds.** Seven PFCAs (PFBA, PFPeA, PFHxA, PFHpA, PFOA, PFNA, PFDA),
  five PFSAs (PFBS, PFPeS, PFHxS, PFHpS, PFOS), HFPO-DA, and three
  fluorotelomer alcohols (4:2, 6:2, 8:2 FTOH).
- **Four concentrations** only (3, 30, 60, 100 µM), n = 3 or 5 replicates with
  SD and SEM reported.
- **Most compounds never reach 50% activation.** PFBA tops out at 24.6% of
  maximum, PFBS at 18.7%, and all three FTOHs sit at 2–5% — effectively
  inactive. An EC50 is bracketed for only a handful, so for most compounds the
  label is censored, not measured. Same failure mode as ">5000 mg/kg" in the
  LD50 set.
- **The structural variation is almost entirely chain length within two
  homologous series.** Effective independent clusters: about four (PFCA, PFSA,
  ether, telomer). Not sixteen.

**Verdict: do not plan a test.** This is the same trap as the mitochondrial
MTI entry (8 compounds, one homologous series). The replicate structure is
good enough to measure noise, and there is nothing to measure it on.

Useful as a *mechanistic* record: the published finding is that
perfluorocarboxylated ethers are the strongest class and polyfluorotelomers
the weakest, with potency correlating to percentage activation at R² = 0.702.

### N3 — NRL fire-suppressing surfactant database: the right endpoint, the wrong chemistry

`10.1021/acsomega.5c01726`, open access, Naval Research Laboratory. Open
version at PMC12461422; the data ships as an XLSX in the supporting
information. This is the fire-foam endpoint you asked about, and it is the
richest *application* dataset found in thirteen rounds.

What it holds:

- **132 individual materials**, of which **71 have defined structures with
  SMILES files** (plus the solvent DGBE; 72 SMILES-linked in total, and 19
  polydisperse materials carry multiple SMILES). The other 61 are commercial
  surfactants of undefined composition.
- **Surface tension** on 126 surfactants and mixtures; **161 surface tension
  measurements** and **89 interfacial tension measurements** as of September
  2023.
- **CMC values on 130 materials**, including 77 mixtures.
- **211 fire extinction profiles** — 136 heptane, 75 gasoline, at 19 cm pool
  scale, across variable foam flow rates.
- Plus fuel-induced foam degradation and heptane flux through a foam layer.

Real structures, real SMILES, multiple properties, and an endpoint that is
unambiguously about application performance rather than hazard. So why is this
not the top of the list?

**Because the database was built to develop fluorine-*free* foams.** Of the 71
structured surfactants, **39 are silicone-containing**. The paper names
Capstone 1157N and PFOA as fluorinated; it gives no total fluorinated count,
and the whole research programme exists to replace fluorosurfactants with
siloxanes and glucosides.

That matters for a specific technical reason. Your seven models were trained
on fluorinated chemistry — the BDE model on parent and fragment fingerprints
of PFAS, the property models on fingerprints plus descriptors over a
fluorinated dataset. A siloxane or an alkyl glucoside is outside their
applicability domain. Predicting logKow for a trisiloxane from a PFAS-trained
ElasticNet is extrapolation, and the prediction carries no warranty.

So the DFT features cannot be computed meaningfully for most of this set, and
the fluorinated subset is small enough that it is probably not testable.

**Verdict: do not plan a feature-validation test. Flag it as the destination
instead.** This is exactly the comparison your platform exists to serve —
ranking candidate replacements against the incumbent on a performance
endpoint. That is a product use case, not a way to prove the features earn
their place. Worth keeping separate in your head: a dataset can be the right
answer to "what is this platform for" and the wrong answer to "do these
features work".

**Action if you want it anyway:** pull the SI XLSX and count the fluorinated
subset among the 71 structured materials. If it exceeds 30, reconsider.

### N4 — Critical micelle concentration: small where it counts, large where it does not

CMC is mechanistically attractive. Micellisation is driven by the free energy
of transferring the tail out of water, which is what a partition coefficient
measures, so logKow has a direct claim. Fluorinated surfactants are also
*known* to break the hydrocarbon correlation: fluorocarbon chains have a
larger cross-section and lower cohesive energy density, which is why PFOA
reaches a minimum surface tension near 15–17 mN/m where SDS stops around
38 mN/m. A model fitted to hydrocarbon surfactants should be wrong on PFAS for
a stated physical reason — the same shape of argument as BCF.

The data does not cooperate.

- **PFAS-specific experimental CMC: roughly 10 to 35 compounds.** Bhhatarai &
  Gramatica (`10.1021/es101181g`) assembled aqueous solubility, vapour
  pressure and CMC for perfluorinated chemicals and report 10–35 compounds per
  property. That is the ceiling on fluorinated CMC data, and it is below the
  threshold for a confirmatory test even in the favourable regime.
- **General surfactant CMC corpora are large**: 593 surfactants across five
  classes (`10.1016/j.jmgm.2024.108757`, best model SVR R² 0.974), 779
  surfactants (`S092777572402140X`), 231 gemini cationics, 181 anionics. And
  one substantial compilation holding **6,943 measurements on 1,651 compounds
  from 331 literature sources**, covering CMC, surface tension at CMC,
  surfactant efficiency (C20), surface pressure at CMC, minimum molecular area
  and maximum surface excess.
- The existing PFAS CMC QSPR (`10.1080/1062936X.2024.2337011`) tells the story
  in its own design: it builds **Type I models on fluorinated compounds only
  and Type II models on the whole mixed dataset**, which is what you do when
  the fluorinated subset is too small to stand alone.

**Verdict: do not plan a confirmatory test on fluorinated CMC alone.** The
honest framing is that this is a transfer-learning problem, not a
feature-ablation problem: train on 1,651 general surfactants, then ask whether
DFT features computed on the fluorinated subset correct the residual. That is
a different and harder experiment than the three-arm design, and it needs the
fluorinated subset counted first. Record as a secondary route.

Also noted in passing: **vapour pressure and aqueous solubility for PFAS are
the same 10–35 compounds** from the same source. Both are fate and
application properties, both too small.

### Running tally of hard negatives

Endpoints now explicitly ruled out, with the reason, so nobody re-opens them:

| endpoint | n | why not |
|---|---|---|
| in vivo apical toxicity | 2–14 distinct PFAS per effect | too few, per RSC 358-study review |
| immunotoxicity | — | EPA's critical effect is epidemiological, not molecular |
| spray coatings, adhesives, release liners, textiles, paper | — | formulation-level, no molecular dataset |
| thermal destruction | 2 | best BDE fit mechanistically, two compounds exist |
| mitochondrial MTI | 8 | one homologous series |
| degradation kinetics | 30 | PFOA + PFOS are 51% of records, unreleased, incumbent uses a bandgap |
| anion-exchange selectivity | 9 | chain length works almost exactly; the control case |
| **PPARα activation** | **16** | **two homologous series, mostly sub-50% activation** |
| **deiodinases (DIO1/2/3, IYD)** | **3–17** | **ideal redox mechanism, no data** |
| **fluorinated CMC / vapour pressure / aqueous solubility** | **10–35** | **below threshold; transfer-learning route only** |
| **NRL foam database** | 71 structured | **built for fluorine-free chemistry; outside your models' domain** |
| blood–brain / CSF partition | 4–43, 5–11 reliable | external validation only |
| Zenodo hTTR compilation | 391 rows / 20 studies | names only, six incompatible assays |


---

## Round 14 — The application sectors, swept deliberately

Status: **REPORTED** throughout. Nothing in this round has been downloaded or
counted locally yet. Every figure is from a paper or database description and
carries that uncertainty.

Thirteen rounds leaned toward hazard endpoints. This round works the other
side: the sectors PFAS are actually *used* in. The organising question is no
longer "is this toxic" but "what number does an engineer specifying this
chemical care about".

Two sectors turned out to matter. One of them is the first real home for the
redox models.

---

### P1 — Fluorinated gases: radiative efficiency, GWP, atmospheric lifetime

**The strongest application endpoint found in fourteen rounds.**

- **Hodnebrog et al. 2013**, *Reviews of Geophysics* `10.1002/rog.20013` —
  radiative efficiencies and global warming potentials for **more than 200
  compounds**: CFCs, HCFCs, HFCs, PFCs, SF6, NF3, hydrofluoroethers and
  related halogenated compounds. Also gives Global Temperature change
  Potentials for selected gases.
- **Hodnebrog et al. 2020 update**, `10.1029/2019RG000691` — adds around
  **500 absorption spectra** beyond the 2013 review, new atmospheric lifetimes
  from WMO (2019), and instantaneous plus lifetime-corrected REs and GWPs for
  **45 halogenated compounds not previously in the literature**.
- Open access routes: PMC7518032 for the 2020 paper;
  `centaur.reading.ac.uk/31338` hosts the 2013 PDF.

**Labels available per compound:** radiative efficiency in W m⁻² ppb⁻¹,
atmospheric lifetime, and direct GWP at 20, 100 and 500 year horizons. Tables
are organised by family — Table 7 covers HFCs, Table 3 in the 2020 paper
covers the 40 most abundant halocarbons.

**Dynamic range is enormous and chemically driven.** CF₃CF₂CH₃ (HFC-245cb) has
a lifetime of 47.1 years; CF₃CF=CH₂ (HFC-1234yf) has a lifetime of 10.5 days.
That is more than three orders of magnitude between two molecules differing by
one double bond — and it is the entire commercial reason HFO refrigerants
replaced HFCs.

**Why this fits your models, specifically:**

*Radiative efficiency* is set by the infrared absorption cross-section
integrated over the atmospheric window. That cross-section is governed by the
**derivatives of the dipole moment with respect to normal-mode
displacement** — the IR intensity of each vibration. Your dipole moment model
(MAE 1.149 D) predicts the static dipole, not its derivatives, so the claim is
one step removed rather than direct. State that honestly. But a static dipole
and a HOMO–LUMO gap together carry real information about bond polarity and
polarisability, which is what sets those intensities.

*Atmospheric lifetime* for the H-containing members is controlled by the OH
reaction rate, which depends on the **C–H bond dissociation energy**. That is
the BDE model's actual job, and it is the same physics as the AtmVOCkin entry.
The two endpoints are mechanistically linked, which means a model that works
on one is testable on the other.

**Why this fits the platform's purpose.** This is a *replacement-screening*
endpoint in the most literal sense available. HFO-1234yf displaced HFC-134a
because its lifetime is 10.5 days instead of years. An engineer choosing a
blowing agent, a refrigerant, a semiconductor etch gas or a heat-transfer
fluid is choosing on GWP. Nothing else in this catalogue is so directly a
decision variable.

**Caveats, and they are real:**

- The REs are themselves **calculated**, from measured or computed absorption
  spectra plus a radiative transfer model. So this is not a clean experimental
  benchmark; it is a careful semi-empirical compilation. Lifetimes are
  literature values, many from WMO assessments.
- The compounds are small and volatile — one to four carbons, mostly. That is
  a narrow slice of chemical space and very different from the C8 surfactants
  the rest of this catalogue is about. Whether your models generalise there is
  an open question, not an assumption.
- The 2013 and 2020 papers overlap; pooling them naively would double-count.
- Tables are in the papers, not shipped as machine-readable files as far as I
  can tell. Extraction will mean parsing PDF tables.

**Verdict: pursue.** Highest-value unexplored lead in the catalogue. Next step
is to pull the open-access PDFs and extract Tables 3 and 7 to count compounds
with complete RE + lifetime + GWP triples.

---

### P2 — Battery electrolytes: the first home for the redox models

This is where oxidation and reduction potential finally have both a mechanism
and a dataset. The mechanism is exact rather than analogous.

An electrolyte's **electrochemical stability window** is bounded below by the
reduction potential of its most easily reduced component and above by the
oxidation potential of its most easily oxidised one. Those are not proxies for
your model outputs — they *are* your model outputs. And fluorination is the
design lever: the literature states plainly that solvent fluorination enhances
oxidative stability by **lowering the HOMO level**, which is your HOMO–LUMO gap
model.

The fluorination-degree effect is strikingly close to your stated interest in
both ends of the range. A **monofluoro** substituent (–CH₂F) improves ionic
conductivity without narrowing oxidation stability, whereas the **difluoro**
(–CHF₂) and **trifluoro** (–CF₃) counterparts do not behave the same way
(`10.1038/s41467-023-36793-6`). That is a one-, two-, three-fluorine
structure–property series in a commercial application.

There is also a large and specific complication worth knowing: for
semifluorinated solvents such as fluoroethylene carbonate, **LiF formation
during reduction and H-transfer during oxidation shift the electrochemical
potential by 1.5–2 V and can shrink the stability window by as much as 3.5 V**
when those reactions are included in the screening procedure
(`10.1088/0957-4484/26/35/354003`). So the single-molecule redox potential is
not the whole story — the relevant quantity involves a lithium-containing
cluster and a reaction pathway. A model predicting isolated-molecule potentials
is predicting an upstream quantity, not the measured window.

**What data exists:**

| source | n | kind |
|---|---|---|
| Electrolyte Genome (JCESR) | **4,830** molecules, IP and EA, ~55,000 QM calculations at B3LYP/6-31+G* | **computed** |
| Electrolyte Genome ROP analysis | **4,178** organic molecules, reduction and oxidation potentials | **computed** |
| EG redox-flow screen | ~1,400 organic molecules | **computed** |
| MPcules (Materials Project) | **>170,000** molecules by DFT | **computed** |
| Zenodo `11036086` | solvation and ionization energies, QM9 + EGP + GDB17 + ZINC subsets, `EGP.json` downloadable | **computed** |
| **OROP** | **193 organic molecules**, experimentally measured redox potentials in acetonitrile and DMF | **experimental** |
| OMEAD | ~20,000 small organic molecules | mixed / computed |

**Read that table carefully, because it is the catch.** The large datasets are
all computed. Your oxidation and reduction potential models were trained to
reproduce *your own* DFT. Benchmarking them against someone else's DFT at a
different functional, basis set and solvation model is a method comparison with
a systematic offset — not validation. It would tell you how two levels of
theory differ, not whether your models predict reality.

The only experimental set here is **OROP at 193 molecules**, and it was
compiled for redox-active organics (quinones, quinoxalines and similar), so the
**fluorinated subset is probably small and must be counted before this is
called a target.** That count is the deciding question for this entry.

**Two distinct opportunities, which should not be conflated:**

1. *Validation* — needs OROP's fluorinated subset, or experimental linear-sweep
   voltammetry onset potentials gathered from the electrolyte literature. Both
   likely small. This is the honest test and it may not be available.
2. *Extension* — EG covers 4,830 molecules at considerable expense. If your ML
   models reproduce your DFT at a fraction of the cost, the platform could
   screen far wider. That is a genuine capability claim and the natural use for
   these models. But it is a product feature, not evidence the features add
   information, and it should be written up as such.

**Verdict: pursue, with the validation question first.** Count OROP's
fluorinated members. If it exceeds 30, this becomes the redox models' test
bed and closes the biggest gap in the catalogue. If not, the extension framing
is still worth having, and the deiodinase panel (M1b) remains the experiment
somebody should run.

---

### P3 — Refrigerant thermophysical properties: hard negative

**NIST REFPROP** (Standard Reference Database 23) documents models for **147
fluids** in its current version; version 9.1 held 105 pure fluids.

Three reasons this does not work:

- It is explicitly **not** an experimental compilation. NIST states that
  unlike its other databases, REFPROP "does not contain critically evaluated
  experimental data, but rather it is a computational database" — Helmholtz
  energy equations of state fitted to data.
- 147 fluids is the total across every family it covers — cryogens,
  hydrocarbons, natural gas constituents, solvents, siloxanes, biodiesel
  constituents, lubricants, alcohols, glycols. The fluorinated subset is a
  fraction of that.
- The properties — critical temperature, density, enthalpy, thermal
  conductivity — are bulk thermodynamic quantities set by cohesive energy and
  molecular size. None of your seven models addresses them.

Worth recording one adjacent fact: experimental coverage of the newer
low-GWP fluids is thin. Only **22 HFO-containing blends and one
HCFO-containing blend** have density data. That is a genuine data gap in a
commercially urgent area — but filling it needs a calorimeter, not an ML model
of redox potentials.

**Verdict: do not pursue.**

---

### P4 — Electronics and dielectrics: hard negative, for a structural reason

The physics here is *perfect* and the chemistry is wrong.

Fluorine lowers the dielectric constant and the refractive index because C–F
has low polarisability. The effect is clean and monotone: in fluorinated
polyimides the dielectric constant at 1 kHz falls from **3.3 to 2.6** and the
refractive index from **1.58 to 1.48** as fluorine content rises
(`10.1016/...`, molecular simulation study). Low-κ dielectrics for 5G and
advanced power electronics are a major commercial driver. Polarisability is
exactly what a HOMO–LUMO gap and a dipole moment encode.

And the datasets are polymers. The largest found is **439 polyimides with
dielectric constant values at 1 kHz** (PMC12197143). Your models take SMILES
for discrete small molecules; a polymer repeat unit is a different
featurization problem, and your training set contains no polymers. Predicting a
polyimide's bulk dielectric constant from a PFAS-trained fingerprint model is
not extrapolation at the edge of a domain — it is a different domain.

Small-molecule fluorinated dielectric data exists only in scattered patent
examples and single-material studies (for instance ellipsometric refractive
indices for PFPE and PVDF, `S2352340921007435`, giving n = 1.27 for PFPE).
Not a dataset.

**Verdict: do not pursue with the current models.** Flag instead as the
clearest case where the *mechanism* your descriptors capture is known to drive
a commercial property, but the materials are polymeric. If the platform ever
grows a polymer featurization, this is the first place to point it.

---

### P5 — Surfactant applications: status consolidated

Asked directly, so stated plainly. Surfactant endpoints were covered across
Rounds 12 and 13 and the verdicts stand:

| endpoint | n | verdict |
|---|---|---|
| CMC, fluorinated | 10–35 experimental | below threshold; transfer-learning route only |
| CMC, general surfactants | 593 / 779 / 1,651 compounds | large, mostly non-fluorinated |
| Surface tension at CMC, γCMC | part of the 1,651-compound / 6,943-measurement compilation | same domain problem |
| NRL foam database | 132 materials, 71 with SMILES | built for fluorine-free chemistry |
| Fire extinction performance | 211 pool-fire profiles | formulation-level; the platform's destination, not a feature test |
| Anion-exchange selectivity | 9 | chain length works; the control case |

The pattern across all six is the same and it is worth naming once: **the
large surfactant datasets are mostly not fluorinated, and the fluorinated
datasets are mostly not large.** That is not a search failure — it is a
consequence of PFAS being regulated out of exactly these applications, so the
measurement effort has moved to their replacements, which are silicones and
sugars rather than partially fluorinated analogues.

---

### Sectors not yet searched

Named for completeness, so the gap is visible rather than implied:

- **Perfluoropolyether lubricants and greases** — viscosity index, thermal
  decomposition onset, vapour pressure. The OECD lubricants report Chapter 3
  remains an unpulled lead from Round 8.
- **Fuel cells and PEM membranes** — proton conductivity, water uptake, ion
  exchange capacity for Nafion-type ionomers. Likely polymeric, so likely the
  same wall as P4.
- **Pharmaceuticals and agrochemicals** — roughly a fifth of marketed drugs
  and a large share of agrochemicals carry fluorine. ChEMBL is confirmed
  reachable (ChEMBL_37, 2.92M distinct compounds, 24.5M activities) and the
  fluorinated-subset query is still unwritten. This is the largest unexamined
  body of data in the whole exercise, but its endpoints are target-specific
  bioactivities rather than a single property, so it needs a different framing
  than the rest of the catalogue.
- **Chrome plating mist suppressants, oil and gas, food contact, photovoltaic
  backsheets, medical devices, cosmetics** — all expected to be
  formulation-level like textiles and coatings, which were ruled out in earlier
  rounds. Low priority on that prior, but unchecked.

---

### What Round 14 changes

The shortlist gains one target and one candidate.

**Add to Tier 1: F-gas radiative efficiency and GWP** (P1). More than 200
compounds, an endpoint that is a commercial decision variable, and a
mechanistic link to both the dipole model and the BDE model. Extraction cost
is parsing PDF tables.

**Add as a conditional: battery electrolyte redox potentials** (P2),
conditional on counting OROP's fluorinated subset. If it clears 30 compounds,
the redox models have their first and only experimental test.

Two of the three sector hard negatives — refrigerant thermophysics and
electronic dielectrics — fail for the same underlying reason the NRL foam
database failed: **the property is real and commercially important, but the
material is either a polymer or a bulk fluid, and the models are
small-molecule models trained on fluorinated chemistry.** That is a boundary
worth stating explicitly in the platform's documentation, because it defines
what the thing is for.


---

## Round 15 — Polymers, after a correction

Status: **REPORTED**. Nothing here downloaded or counted yet.

### A retraction first

Round 13 ruled out the NRL foam database and Round 14 ruled out electronic
dielectrics, both on the same reasoning: the materials are polymers, your
models were trained on small fluorinated molecules, therefore the predictions
are out of domain.

That reasoning was wrong, and wrong in a way that mattered, because it
dismissed an entire sector on a premise the platform was built to defeat.

The correction, in Nate's words: *"We can always add polymers. The point of
the ML models is to be able to handle bigger molecules like polymers. I can't
run a DFT over 31 heavy atoms."*

That is the actual architecture of the thing. The DFT pipeline has a hard
ceiling at roughly thirty heavy atoms. The ML models exist precisely so that
property predictions can continue past that ceiling, where no DFT reference
can ever be computed. Extrapolating to large molecules is not a failure mode
of these models — it is their function.

And a Morgan fingerprint has no size limit. A 2048-bit hashed count vector is
the same width for a C4 acid and a polyimide repeat unit.

So the right framing inverts. Polymer property data is not unusable for lack
of a domain match. **It is the only available test of whether the
extrapolation works at all.** Everywhere else in this catalogue, a DFT value
could in principle be computed as a check. Beyond thirty heavy atoms it cannot,
so experimental polymer data is the sole arbiter. That makes it more
load-bearing than the small-molecule endpoints, not less.

Two caveats that survive the correction, stated so they are not forgotten:

- **Element coverage is a different question from size.** Scaling from a C8
  acid to a C40 fluoropolymer is interpolation in size over the same elements.
  A trisiloxane introduces silicon, which the training set may contain none
  of. The first is the extrapolation the models are for; the second is a
  genuine hole. So the NRL foam database is partly rehabilitated — its
  fluorinated members, not its silicones.
- **Polymer notation.** Polymer databases use repeat-unit SMILES (pSMILES)
  with connection points marked by asterisks. Your pipelines take ordinary
  SMILES. This needs a convention — cap the ends, or fingerprint the asterisk
  notation directly. It is a solved problem in the literature: the
  high-temperature polymer work below trained on **Morgan fingerprint
  representations of polymer structures**, which is exactly your featurization.

---

### Q1 — Gas permeability, diffusivity and solubility: the home for logKaw

**The most promising entry in this round, and it may close the last orphaned
model.**

Permeability decomposes as P = D × S — diffusivity times solubility. That
decomposition is the whole point for your purposes:

- **S, the solubility coefficient, is a partition coefficient.** It is the
  equilibrium partitioning of a gas out of the gas phase and into a condensed
  polymer phase. That is mechanistically the same class of quantity as an
  **air–water partition coefficient**.
- Your **logKaw** model (Ridge, 2060 features, reported 0.598) has had **zero
  experimental validation points** in fifteen rounds. The audit established
  that Endo 2023 measured logKow for nine compounds and that its K_AW and K_OA
  values were *predicted*, not measured. This is the first endpoint family
  where a gas-to-condensed-phase partition coefficient is measured in quantity.
- **D, diffusivity**, is governed by free volume and chain stiffness — not
  obviously any of your seven models. Worth modelling separately rather than
  pretending otherwise.

And fluoropolymers are not incidental here; they are central to the field.
Perfluorinated glassy polymers such as the Teflon AF family are benchmark
high-free-volume, high-permeability membrane materials. PTFE and PVDF are
standard. The fluorinated subset should be substantial.

**Datasets, with what each actually holds:**

| source | polymers | data | access |
|---|---|---|---|
| **Membrane Society of Australasia** — Polymer Gas Separation Membrane Database | — | experimentally measured polymer gas permeabilities | **explicitly open source**, `membrane-australasia.org` |
| Thornton/Robeson-derived compilation | **603** | **3,618 entries** across CO₂, N₂, H₂, He, O₂, CH₄ | from the MSA database, published |
| Simulation–experiment fusion (`10.1038/s41524-024-01373-9`) | **820** → expanded to **1,050** | **3,748 permeability, 709 diffusivity, 550 solubility** values; 5,007 data points | published |
| Interpretable discovery set "dataset A" | **778 homopolymers**, 353 unique chemistries | ≥1 gas permeability each, from PoLyInfo + MSA | published |
| Targeted-backbone study | **1,865 unique polymers** | experimental permeabilities verified against original reports | OSTI |
| **University of Bath** `10.15125/BATH-01709` | **204 pure dense membranes** | gas permeability **plus ATR-FTIR spectra** | **openly deposited** |
| PoLyInfo-derived refined set | 131 | six-gas permeabilities with morphology and chemical-family descriptors | published |

**The 709 diffusivity and 550 solubility values are the prize.** Most of this
literature reports only permeability, which conflates the two mechanisms. A
set that separates S from D lets you test the partition models against S
directly, where they have a claim, instead of against P, where they only have
half a claim.

**Existing models to beat:** Polymer Genome predicts permeability for six
gases from six distinct datasets, and is described as the only permeability
model integrated into a public platform. One study applied its trained models
to **12,769 previously synthesised polymers from PoLyInfo**. So there is a
named incumbent with public predictions — the best kind of comparison.

**Verdict: pursue, and pursue first among the polymer entries.** Start with
the Bath dataset (openly deposited, 204 membranes, DOI resolvable) and the MSA
database (explicitly open). The question to answer before anything else: how
many of the 603–1,050 polymers are fluorinated, and how many of those have
**S** rather than only **P**.

---

### Q2 — Dielectric constant and refractive index: reinstated

Round 14 called this a hard negative. Reinstated.

The physics was never in doubt — fluorine lowers polarisability, so in
fluorinated polyimides the dielectric constant at 1 kHz falls from **3.3 to
2.6** and the refractive index from **1.58 to 1.48** as fluorine content rises.
Polarisability is what a HOMO–LUMO gap and a dipole moment encode. The only
objection was the polymer domain, and that objection is withdrawn.

| source | content |
|---|---|
| **Polyimide dielectric set** (PMC12197143) | **439 polyimides** with dielectric constant at 1 kHz, from the literature |
| **Polymer Genome, frequency-dependent dielectric constant** | measured at **nine frequencies from 60 Hz to 10¹⁵ Hz** — experimental |
| Polymer Genome, computed | static dielectric constant of polymer crystals (**383** polymers), refractive index of crystals (**383**), crystal bandgap (**562**), polymer-chain bandgap (**3,881**) |
| **Khazana** (Ramprasad group) | DFT-computed refractive index, dielectric constant and bandgap; built as an open informatics platform |
| PoLyInfo | hundreds of properties including refractive index and dielectric constant |

The frequency-dependent set is the interesting one. Dielectric constant across
nine decades of frequency separates **electronic** polarisation (optical
frequencies, which is where a HOMO–LUMO gap and refractive index live) from
**orientational** polarisation (low frequency, which is where a dipole moment
lives). That is not one target — it is a designed experiment that pulls apart
exactly the two physical quantities two of your models predict.

A clean prediction follows, and it is falsifiable: the **dipole moment** model
should carry information at low frequency and lose it at optical frequency,
while the **HOMO–LUMO gap** should do the reverse. If both features help
equally at all nine frequencies, something is laundering fingerprint
information and the `fpc6` control should catch it.

**Verdict: pursue.** 439 polyimides is a real set, and the
frequency-resolved data makes it the most mechanistically discriminating test
in the whole catalogue.

---

### Q3 — Thermal and solubility properties: large, open-ish, weaker mechanistic claim

Recorded for completeness and because the sizes are far beyond anything else
here.

- **Glass transition temperature.** PoLyInfo holds **61,000 Tg values**. A
  published study collected **nearly 13,000 real homopolymers** and trained on
  **6,923 experimental Tg values using Morgan fingerprints**, then identified
  more than 65,000 candidates with Tg > 200 °C against roughly 2,000 known
  high-temperature polymers. Polymer Genome's own experimental Tg set holds
  **5,076 polymers**.
- **Solvent compatibility.** PoLyInfo contains **29,777 soluble and insoluble
  polymer–solvent pairs spanning 6,455 polymers and 326 solvents**; Polymer
  Genome's solvent/non-solvent set is **6,721 polymers** — its largest.
- Polymer density, thermal conductivity, melting point also present.

The mechanistic link to your seven models is weaker. Tg is set by chain
stiffness, packing and intermolecular cohesion. A BDE is about breaking one
bond, not about segmental motion. **Solvent compatibility is the exception** —
that is a solubility-parameter problem, which is partitioning, so logKow has a
claim there and the 6,455-polymer set is enormous by this catalogue's
standards.

**Verdict: Tg is low priority despite its size. Polymer–solvent
compatibility is worth a look** on the strength of the logKow claim and the
6,455 polymers.

---

### The licensing problem, which must be settled before any of this

**PoLyInfo is the largest polymer property database — over 18,000 homopolymers
and 7,000 copolymers drawn from about 20,000 papers, around 470,000 data
points — and it is not open.** One source states plainly that it "is not
available for public use, so cannot be used for open research in polymer
informatics."

That matters because you asked specifically for open-source experimental data.
The route around it is that derived subsets *have* been published, and those
are usable:

- 12,165 canonical pSMILES released as a reference distribution
- the 6,923-polymer experimental Tg training set
- the 778-polymer / 353-chemistry permeability "dataset A"
- the 131-polymer six-gas refined permeability set
- the Bath 204-membrane deposit, which is independent of PoLyInfo

So the practical order is: **Bath deposit and the Membrane Society of
Australasia database first** (both open), then published PoLyInfo-derived
subsets, and treat PoLyInfo itself as a reference for what exists rather than
a source to pull.

---

### What Round 15 changes about the shortlist

Three things.

**logKaw may have a home.** Gas solubility coefficients in polymers (Q1) are
the first measured gas-to-condensed-phase partition data found in fifteen
rounds. If the fluorinated subset with separated **S** values clears 30
compounds, all seven models have a test and the catalogue is complete.

**The frequency-resolved dielectric data (Q2) is the sharpest single test
available.** Nine frequencies spanning electronic to orientational
polarisation, against two models that should behave oppositely across that
range. Most endpoints here can only tell you whether features help; this one
can tell you *why*, and would catch fingerprint laundering on its own.

**The polymer dismissals in Rounds 13 and 14 are withdrawn.** The NRL foam
database is partly reinstated — its fluorinated members. Electronic
dielectrics are fully reinstated. The boundary that actually constrains these
models is **element coverage**, not molecular size: silicon is a hole, more
carbons are not.
### Q1a — The Bath permeability deposit, downloaded and counted

Status: **VERIFIED**, counted locally. `20_bath_permeability.py`.

Pulled `10.15125/BATH-01709` from `researchdata.bath.ac.uk/1709` — **CC-BY
4.0**, confirmed from the landing page, two files totalling 31 KB.

As a dataset it is unusually clean:

- **204 polymers**, each with repeat-unit SMILES, chemical family, category
  (amorphous / semi-crystalline), Tm and Tg.
- **203 of 204 have all six gas permeabilities** — He, H₂, CO₂, N₂, O₂, CH₄,
  in Barrer. That is near-complete coverage, which almost nothing else in this
  catalogue manages.
- Permeabilities span **eight orders of magnitude** (N₂ from 2.6 × 10⁻⁷ to
  35.9 Barrer; He from 3.2 × 10⁻⁵ to 840).
- **Tg on all 204.**

And it is unusable for our purpose, for one reason.

**Only 7 of the 204 polymers contain fluorine.**

| polymer | family | F per repeat unit |
|---|---|---|
| Poly(vinyl fluoride), PVF | Polyvinyl | 1 |
| Poly(vinylidene fluoride), PVDF | Fluoropolymer | 2 |
| Teflon, PTFE | Fluoropolymer | 2 |
| Poly(2,2,2-trifluoroethyl methacrylate) | Fluoropolymer | 3 |
| Poly(2,2,3,3-tetrafluoropropyl acrylate) | Fluoropolymer | 4 |
| Poly(2,2,3,3-tetrafluoropropyl methacrylate) | Fluoropolymer | 4 |
| Poly(4-fluorostyrene) | Polystyrene | 1 |

Six are labelled `Fluoropolymer`; two carry fluorine under other family
labels (PVF as a polyvinyl, poly(4-fluorostyrene) as a polystyrene), which is
a reminder that the family column is not a reliable fluorine filter on its own.
All seven have complete six-gas data.

The set is dominated by acrylics (54), polyolefins (22) and polystyrenes (17),
with 72 in "Other". It is drawn from PoLyInfo, which is a general polymer
database, not a membrane-performance one.

**Verdict: do not plan a test on this deposit.** Seven compounds is the
mitochondrial-MTI situation again.

**What it does tell us, descriptively.** The seven fluorinated polymers sit
*above* the general trade-off: median log₁₀ O₂ permeability 0.41 against 0.15
for the other 189, and median O₂/N₂ selectivity 4.78 against 3.82. Higher
permeability *and* higher selectivity at once. That is the known
perfluoropolymer advantage — high free volume from the stiff, bulky
fluorocarbon backbone. With n = 7 this is an observation, not a result, but it
is consistent and it is the reason perfluoropolymers matter in this field at
all.

**A data-quality defect to report, and a warning.** Chlorine is missing from
the deposited file. The byte string `Cl` appears **zero times** in 24,359
bytes. So PVC's repeat unit is given as `*CC()*` instead of `*CC(Cl)*`, and
poly(chlorotrifluoroethylene) as `*C(C(F)(F)*)()F` with an empty bracket where
the chlorine belongs. The `Atoms` column shows the same gap — `"C, H, , F"`.
This is in the deposit itself, not an artifact of downloading; eight of the
204 SMILES fail to parse in RDKit as a result.

Anyone using this file for halogen chemistry would silently train on
de-chlorinated structures. Worth an email to the depositor. It does not affect
the seven fluorinated entries, whose fluorine is intact.

**What this changes about Q1.** The prior on the larger permeability sets just
got worse, but not fatally, and the reason matters. If a general polymer
database yields 3.4% fluorinated (7 of 204), then the 603-polymer and
1,050-polymer compilations would give roughly 20 to 36 fluorinated members —
borderline at best.

But the Bath set is PoLyInfo-derived and general. A **membrane-performance**
compilation should be enriched in exactly the high-free-volume materials that
fluoropolymers exemplify: the Teflon AF family (AF1600, AF2400), Hyflon AD,
Cytop and other amorphous perfluoropolymers are benchmark membrane materials
and none of them appears in this deposit. So the fluorinated fraction in the
Membrane Society of Australasia database could be considerably higher.

**Revised next step for Q1:** check the MSA database and the 1,050-polymer
fusion set specifically for the amorphous perfluoropolymer family. If
Teflon AF2400 and its relatives are present, the fluorinated subset is worth
counting properly. If the larger sets are also around 3%, the polymer
permeability route caps out near 30 compounds and should be recorded as
borderline rather than promising.

The MSA site returned no direct data links in its markup and the database page
404s at the obvious path, so it needs navigating rather than fetching.


---

## Round 16 — logKaw has a home, and the catalogue is complete

Status: **VERIFIED**, extracted and counted locally. Scripts
`scripts/henry_*.py` run in the sandbox against the published database; the
extracted subset is at `reports/21_henry_fluorinated_measured.csv`.

### How this was missed for fifteen rounds

A Henry's law constant is the equilibrium ratio of a species' abundance in the
gas phase to its abundance in water. That is an air–water partition
coefficient. **That is logKaw**, up to a unit convention.

Fifteen rounds went looking for "logKaw validation data" and never asked the
obvious question, which is whether the canonical Henry's law compilation
exists. It does, it is enormous, it is open, and it is machine-readable.

The route in was a detour. Chasing perfluoropolymer gas-separation membranes
led to fluorinated refrigerant solubility in ionic liquids, which is a
Henry's-law problem, which led to the compilation. Worth recording as a
lesson: the endpoint was named in the wrong vocabulary, so fifteen rounds of
searching for the model's name found nothing while the data sat under the
property's name.

### R1 — Sander's Henry's law compilation, fluorinated subset

**Source.** Sander, R., *Compilation of Henry's law constants (version 5.0.0)
for water as solvent*, Atmos. Chem. Phys. 23, 10901–12440, 2023,
`10.5194/acp-23-10901-2023`. Open access. The whole compilation holds
**46,434 values for 10,173 species from 995 references**, online at
`henrys-law.org`.

**Machine-readable edition.** `github.com/chrispbsmolen/henrys-law-constants`
— tidy CSV, Parquet and SQLite with an errata layer, also on Zenodo
(`10.5281/zenodo.24091878`) under **CC-BY 4.0**. Reachable from the sandbox,
unlike almost every other source in this catalogue, because GitHub is on the
allowlist.

**Fluorinated content.** Fluorine counted by tokenising molecular formulae
into element symbols — not by searching for the letter F, which would count
every iron compound:

- **486 fluorinated species**
- **all 486 carry an InChIKey**; 473 carry a CAS number
- distribution: 92 with one fluorine, 53 with two, **119 with three**, 28 with
  four, 44 with five, 25 with six, 44 between seven and twelve, and four above
  sixteen (up to 52)
- **264 species at one to three fluorines; 222 at four or more**

That three-fluorine peak is the CF₃ group again — the same signature seen in
ECOTOX and in the Degitz screen. The replacement end and the legacy end are
both well populated.

### The provenance split, which is the whole finding

The compilation records *how* each constant was obtained, and this is where
the entry nearly went wrong. Of **1,990 Henry's law values** on fluorinated
species:

| htype | meaning | values |
|---|---|---|
| **Q** | **calculated from a QSPR model** | **1,028** |
| ? | how it was obtained is unclear | 324 |
| **M** | **the cited paper presents the original measurements** | **233** |
| **V** | **vapour pressure divided by aqueous solubility** | **185** |
| L | the cited paper is a literature review | 139 |
| X | original paper unavailable | 40 |
| C | citation of an unobtainable reference | 28 |
| E | estimate | 7 |
| T | thermodynamic calculation | 3 |
| R | recalculation | 2 |
| W | probably wrong | 1 |

**More than half the fluorinated values are themselves QSPR predictions.**
Validating the logKaw model against those would be scoring one model's
predictions against another's — the same trap the Electrolyte Genome sets, and
it has to be refused the same way.

L and X look harmless and are not: a literature review reports somebody
else's number, so pooling it with M double-counts the same measurement.

So the experimental count is M, with V reported separately because vapour
pressure over aqueous solubility is derived but experimentally grounded.

### R1a — The measured set (htype = M)

| | |
|---|---|
| **species** | **114** |
| values | 232 |
| **independent references** | **75** |
| log10 Hscp range | −6.92 to 2.90 — **9.82 orders of magnitude** |
| label SD | 1.845 → mean-prediction MAE **1.472** |
| **replicated species** | **45** (163 values) |
| **pooled within-species SD** | **0.319 log units** |
| **irreducible MAE floor** | **0.254 log units** |
| noise as share of signal | **17.3%** |
| fluorination | 43 at 1–3 F, 49 at 4–9 F, 22 at 10+ F |
| identifiers | InChIKey on all 114; CAS on 103 |

**114 species with 75 independent references** is comfortably above the 30–50
threshold, and the 45 replicated species give a noise floor measured rather
than assumed.

That floor — **0.254** — is almost exactly the LD50 set's 0.243, and far
better than ECOTOX's 0.39–0.41. But where LD50 had a floor that consumed the
whole available effect, here the floor is **17.3% of the mean-prediction
error**, leaving 83% of headroom against a nearly ten-order-of-magnitude
dynamic range.

The species are real PFAS, not just refrigerants: PFOA, perfluoroheptanoic
acid, 6:2 / 8:2 / 10:2 fluorotelomer alcohols, 8:2 FTCA, 8:2 FTS, N-MeFOSA,
N-EtFOSA, perfluorohexyl iodide, and the chlorofluorocarbon and
hydrofluorocarbon families alongside them.

Subcategories of the measured-plus-derived set: 101 organic fluorine, 53
chlorofluorocarbons, 19 sulfur-containing, 6 mixed bromine/chlorine/fluorine,
5 phosphorus, 3 elemental fluorine, 3 iodocarbons.

### R1b — Adding the VP/AS-derived values (htype = M or V)

| | |
|---|---|
| species | **192** |
| values | 412 |
| references | 95 |
| fluorination | 101 at 1–3 F, 69 at 4–9 F, 22 at 10+ F |
| replicated species | 83 (303 values) |
| pooled within-species SD | 0.489 |
| irreducible MAE floor | **0.390** |

Adding V buys 78 more species at the cost of raising the floor from 0.254 to
0.390. **The log10 range also blows out to 19.88 orders of magnitude**, with a
maximum of +12.95, which is not credible for a Henry's law solubility constant
and marks at least one unit or sign error surviving into the compilation.

**Recommendation: train on M, and hold V as a sensitivity check.** If a
conclusion survives both, it is robust to the provenance decision; if it does
not, M is the defensible set.

### R1c — The QSPR values, for contrast

Worth reporting because it shows the exclusion was right rather than fussy.
The htype = Q rows give 288 species — more than the measured set — from only
**30 references**, with a pooled within-species SD of **1.130** and a log10
range of **36.5 orders of magnitude**.

So the calculated values are simultaneously more numerous, far more scattered,
and vastly less independent: 288 species from 30 sources against 114 species
from 75. A cluster-level bootstrap on the Q set would expose that immediately.

### Caveats, stated plainly

- **Outlier screening is required before use.** The compilation itself carries
  an htype for "probably wrong", and the M+V and Q ranges contain values that
  cannot be right. The M-only set's range (−6.92 to 2.90) is physically
  sensible; the wider sets are not.
- **Temperature.** Henry's law constants are temperature-dependent. The
  compilation standardises, and `mindhr_K` carries the temperature dependence
  where it was reported, but some rows give only a temperature dependence and
  no value at the reference temperature. Those were excluded.
- A handful of "species" are not simple molecules — the 52-fluorine entry is a
  PFBHA derivatisation product, which is a reagent adduct rather than a
  compound anyone would screen.
- 114 is modest. It clears the threshold; it does not make this a large set.

### What Round 16 changes

**All seven models now have a target.** The table that has had blanks in it
since Round 1 is full:

| model | target | n | floor |
|---|---|---|---|
| BDE | AtmVOCkin OH rate constants | 289 | not yet measured |
| HOMO–LUMO gap | AtmVOCkin; Degitz hTTR | 289; 75 | —; 0.041 |
| dipole moment | Degitz hTTR; F-gas radiative efficiency | 75; >200 | 0.041; — |
| logKow | ECOTOX BCF; fish LC50; partition family | 85; 165 | 0.390; 0.406 |
| **logKaw** | **Sander Henry's law, measured** | **114** | **0.254** |
| oxidation potential | battery window *(conditional on OROP count)* | ≤193 | — |
| reduction potential | battery window *(conditional)* | ≤193 | — |

Five of the seven now have a target with a measured noise floor and a count
above threshold. The two redox models remain conditional, and the deciding
work there is still counting OROP's fluorinated members.

And a methodological note worth carrying forward: **the htype column is the
most useful thing in this entry.** Almost no other dataset in this catalogue
records how each label was obtained. Had it not, this would have looked like
486 species with 1,990 values rather than 114 species with 232 measurements,
and the resulting test would have been scoring a model against other models
while appearing to validate against experiment. Every future dataset should be
interrogated for the same thing before its count is believed.


---

## Round 17 — More application endpoints

Status: **REPORTED**. Nothing downloaded or counted this round.

### S1 — Contact angle and surface energy: a hard negative of a new kind

This one deserves care, because it is the defining PFAS application property —
water and oil repellency is *why* fluorochemicals are in textiles, cookware,
packaging and coatings. If anything should have worked, it is this.

It does not, and the reason is unlike every other negative in this catalogue.
It is not that the data is scarce. It is that **the property barely depends on
the molecular variable.**

Three findings make the case:

- Contact angle on a real surface is dominated by **roughness**, not
  chemistry. Fluorinated silica nanoparticles of critical size 119 ± 12 nm
  give a surface roughness of about 0.697 µm and a water contact angle of
  151 ± 4°; fluorinated graphene oxide composites reach above 170° through
  roughness created on the surface as filler loading rises. Those numbers are
  about morphology. The same molecule on a smooth film behaves completely
  differently.
- Surface energy **saturates**. Fluorinated hybrid coatings show surface
  tensions of 14–16 mN/m with "strong hydrophobic and oleophobic character
  **almost independently from the molecular weight of the starting fluorinated
  oligomer**". That phrase is the verdict: the property is flat with respect to
  the molecular variable.
- The mechanism explains why. What sets the surface energy is **preferential
  segregation of fluorinated segments onto the surface**. Once a monolayer of
  CF₃ groups has assembled at the interface, the surface no longer knows what
  is underneath it. Adding more fluorine, or longer chains, changes nothing.

So the dynamic range that a model would have to predict does not exist.
PTFE's critical surface tension is 19 dyn/cm; the lowest-energy fluorinated
surfaces reach about 7 mN/m. That is a factor of three, against the nine to
ten orders of magnitude available in the Henry's law and ECOTOX sets.

**Verdict: do not pursue.** Record it as the catalogue's clearest example of a
*third* failure mode, distinct from "too few compounds" and "wrong material
class": **the property is real, commercially central, well measured — and
insensitive to structure.** Worth keeping in the platform's documentation,
because a user will ask for repellency prediction and the honest answer is
that repellency is a formulation and surface-engineering problem, not a
molecular one.

**One narrow exception.** Solid surface energy measured on *smooth*
spin-coated films removes the roughness confound and does vary with structure:
the MIT fluorodecyl-POSS work reports γsv = 9.3 mN/m for fluorodecyl T8 with
solid surface energies increasing monotonically across a molecular series,
obtained by extrapolating advancing contact angles to cos θ = 1. That is a
genuine molecular property. It is also one research group and a handful of
compounds. Not a dataset.

### S2 — Refrigerant flammability: live, standardised, and with a BDE hook

This is the real find of the round, and it is the binding constraint on the
entire low-GWP replacement problem — which makes it an unusually honest
application endpoint.

**The standard.** ANSI/ASHRAE Standard 34 and ISO 817 classify every
designated refrigerant on two axes: toxicity (A lower, B higher) and
flammability (**1** no flame propagation, **2L** lower flammability, **2**
flammable, **3** higher flammability). The classification is built from three
measured quantities:

- **lower flammability limit (LFL)** — minimum refrigerant concentration by
  volume that propagates a flame, by the ASHRAE-modified ASTM E-681 test
- **heat of combustion** — the Class 2L/2 boundary sits at 19 MJ/kg
- **laminar burning velocity**

Alongside these the standard tables carry **ODP** and **GWP**, so a single
source gives flammability, ozone depletion and climate metrics on the same
compounds.

**Why your models have a claim, stated at the right strength.**

The hook is real but indirect, and it is worth being precise rather than
enthusiastic:

- **Heat of combustion** is a difference of bond enthalpies between reactants
  and products. For a fluorocarbon it falls as the F:H ratio rises, because
  C–F bonds are strong and the molecule is already partly "oxidised" in the
  relevant sense. A BDE model predicts individual bond dissociation energies,
  which are the ingredients of that total. **Plausible, not direct.**
- **Laminar burning velocity** is set by flame radical chemistry — hydrogen
  abstraction by OH and H radicals. That is the *same* chemistry as the
  atmospheric OH reaction in the AtmVOCkin entry, and it is governed by C–H
  bond strength. **This is the stronger claim**, and it links flammability to
  an endpoint already on the shortlist.
- LFL correlates with heat of combustion, so it inherits the weaker hook.

**Why it matters for replacement screening specifically.** The low-GWP
transition runs straight into this wall: HFOs have single-digit GWP and zero
ODP, and **most of them are mildly flammable (A2L)**. The newer low-GWP blends
introduced to replace R-134a, R-404A and HCFC-22 — R-454A, R-454C, R-455A,
R-457A, with GWPs from under 150 to 300 — are *all* A2L. Flammability is the
price of low GWP, and quantifying that trade-off before synthesis is exactly
what a screening platform is for.

**Status: UNCOUNTED.** The ASHRAE 34 / ISO 817 tables need locating and the
pure-compound count extracted — blends must be excluded, since a blend is a
formulation and its LFL is not a molecular property. AHRI publishes a chapter
on the chemical, physical and environmental properties of ASHRAE 34 and ISO 817
refrigerants which is the obvious place to start. The UNEP Montreal Protocol
RTOC 2022 assessment also carries classification tables.

**Verdict: pursue, pending the count.** Pairs naturally with the F-gas
radiative-efficiency entry — same compounds, same application, and together
they give GWP, ODP, lifetime, LFL and heat of combustion on one chemical set.

### S3 — The NIST refrigerant screen: not a target, but the closest thing to a template

Worth a full entry even though it fails as validation data, because it is the
nearest existing analogue to what this platform is trying to be.

McLinden *et al.*, *Limited options for low-global-warming-potential
refrigerants*, Nature Communications 8, 14476 (2017), `10.1038/ncomms14476`,
open access, with related NIST publications.

The funnel:

| stage | count |
|---|---|
| PubChem starting set | >60 million structures |
| restricted to ≤18 atoms and eight volatility-relevant elements | **184,000** |
| screened on GWP, flammability, stability, toxicity, critical temperature | **56,203** examined → **1,234** candidates |
| boiling point low enough for common equipment | ~60 |
| critical temperature 300–400 K | **62** |
| simulated in the ideal vapour-compression cycle | **138** (full list in the SI) |
| final recommended single-component low-GWP fluids | **27** (28 in a related paper) |

**Why it is not a validation target.** NIST state the method plainly:
properties were estimated "based solely on their molecular structure". These
are QSPR estimates, not measurements. Scoring your models against them would
be the Electrolyte Genome trap and the Sander htype-Q trap for a third time.

**Why it is valuable anyway, in three distinct ways.**

1. **It is the template.** A national metrology institute built a
   structure-based screening cascade for fluorinated replacement candidates,
   screened 56,203 compounds, published the criteria and the funnel, and
   reported how few survived. That is the methodological precedent for the
   platform, in an adjacent chemical space, from an unimpeachable source. The
   screening criteria themselves — GWP, flammability, stability, toxicity,
   critical temperature — are a ready-made specification for what a PFAS
   replacement screen should compute.
2. **The 138-fluid SI is concrete.** Those have detailed equation-of-state
   treatment and cycle simulations, so they are the best-characterised slice.
   A list of 27–28 recommended fluids is a short, hard benchmark.
3. **It states the honest conclusion** that thorough screening of 56,203
   molecules yields a handful, not thousands. Any screening platform should
   expect the same shape of result, and saying so up front is better than
   discovering it later.

**Verdict: pull the SI for the 138-fluid list, treat as template and
benchmark, never as labels.**

### Where the application side now stands

| endpoint | n | status | models |
|---|---|---|---|
| F-gas radiative efficiency / GWP / lifetime | >200 | best application target; PDF table extraction needed | dipole, BDE |
| Sander Henry's law, measured | **114** | **extracted, floor 0.254** | **logKaw** |
| AtmVOCkin OH rate constants | 289 | floor unmeasured | **BDE**, gap |
| **Refrigerant flammability (ASHRAE 34 / ISO 817)** | **uncounted** | **pursue** | **BDE** via burning velocity |
| Polymer dielectric / refractive index | 439 + 9-frequency set | uncounted | dipole, gap |
| Battery electrochemical window | ≤193 exp. | conditional on OROP count | ox/red |
| Polymer gas permeability | ~20–36 est. | borderline | logKaw, logKow |

Ruled out this round: **contact angle and surface energy** (structure-
insensitive), **NIST refrigerant screen as labels** (estimated properties).

Still unsearched: PFPE lubricants, fuel-cell membranes, photolithography,
food-contact migration, semiconductor coolants, mining flotation, oil and gas.

### A pattern worth naming after seventeen rounds

The application endpoints fail in four distinguishable ways, and knowing which
one applies saves re-opening them:

1. **Too few fluorinated compounds** — CMC (10–35), anion exchange (9),
   fluorinated polymer permeability (7 in the Bath set).
2. **Formulation-level, not molecular** — coatings, adhesives, textiles,
   paper, fire-foam performance, refrigerant blends.
3. **Wrong material class for a small-molecule model** — bulk fluid
   thermophysics (REFPROP), silicone surfactants. *Note: polymer size is no
   longer in this category; element coverage is.*
4. **Structure-insensitive** — contact angle and surface energy. The property
   varies with roughness and interfacial segregation, not with the molecule.

The ones that survive share a signature: a **molecular** property, measured on
**discrete compounds**, with a **wide dynamic range** driven by the
fluorination pattern itself. Radiative efficiency, Henry's law constants, OH
rate constants and flammability all have it. Repellency does not.


---

## Round 18 — Coatings, adhesives and packaging, re-opened

Status: **REPORTED**. A correction round.

### What I got wrong, and how

Earlier rounds ruled out spray coatings, adhesives, textiles, paper and
release liners as "formulation-level, no molecular dataset". Nate challenged
that: *"How is there no model end points on anything that is valuable in those
areas? I'm sure people build models around those application end points."*

He is right, and the error has a specific shape worth recording so it is not
repeated.

I searched those sectors for **performance** endpoints — wash fastness, oil
repellency ratings, extinction times, peel strength, stain resistance. Those
genuinely are formulation properties: they depend on binder chemistry, cure
conditions, substrate, add-on weight and surface roughness, and no molecular
descriptor predicts them. That part of the finding stands.

What I never did was search for the **molecular** quantities that formulators
actually compute *underneath* those applications. Those exist, they are
modelled routinely, and two of them are among the better fits in this whole
catalogue.

The lesson: an application is not an endpoint. Asking "is there a dataset for
textile finishing" finds formulation data. Asking "what molecular property
does a textile formulator look up" finds a solubility parameter.

### T1 — Hansen solubility parameters: the most direct hook to the dipole model found anywhere

**What it is.** Three parameters that decompose a molecule's cohesive energy
density: **δD** dispersion, **δP** polar, **δH** hydrogen bonding, with
δt² = δD² + δP² + δH². Two materials are compatible when they sit close
together in that three-dimensional space. It is the standard working tool for
solvent selection in **coatings, adhesives, polymer science, inks and
formulation generally** — precisely the sectors I had closed.

**Why this is different from every other dipole hook in the catalogue.**

δP is not *analogous* to a dipole moment. In Hansen's own formulation it is
**derived from** the dipole moment and the molar volume. Elsewhere in this
document the dipole model's claims are mechanistic arguments — electrostatics
in a binding channel for hTTR, IR intensities for radiative efficiency. Here
the relationship is definitional. If the dipole model predicts dipole moments
well, it should predict δP well, and if it does not, that is diagnostic rather
than ambiguous.

That makes T1 the cleanest possible test of the dipole model specifically.

**Datasets, with the provenance caveat up front:**

| source | compounds | kind |
|---|---|---|
| HSPiP software v6.1.02 library | **10,238** after deduplication and standardisation | largely **group-contribution estimates** |
| extended HSPiP subset used for NLP-embedding work | ~1,200 | mixed |
| Modarresi et al. fit | 1,050 | fitted set |
| Hansen handbook reference estimates | 769 | **accepted reference estimates**, not raw measurement |
| literature compilation for COSMO-RS work | **195** (133 train / 62 test) | literature experimental |
| Mathieu "pencil and paper" curated set | 174 after removing mixtures and incomplete entries; 128 train/validate | literature experimental |

**The caveat is the familiar one and it is serious.** The 10,238-compound
HSPiP library is predominantly estimated by group contribution, and one
author states directly that experimental HSP data exist for only a relatively
small number of compounds. So the big number is not an experimental number.
The defensible experimental sets are the 195-compound and 174-compound
literature compilations. Published model errors on the large set run 0.45,
1.35 and 1.09 MPa^½ for δD, δP and δH respectively — note δP is the
*hardest* of the three to predict, which is exactly where a real dipole model
should help.

**Status: UNCOUNTED, and the count that matters is the fluorinated
experimental subset.** Fluorochemicals are well represented in solvent
libraries (the HSPiP set explicitly includes halides), so this may be better
than the usual 3%.

**Verdict: pursue, with priority.** Two reasons beyond the mechanism. First,
δP is the single property where the dipole model has a definitional rather
than argued claim. Second, if it works, the output is immediately useful to
the application sectors Nate cares about — an HSP predictor for fluorinated
candidates is a formulation tool, not just a validation exercise.

### T2 — Food-contact migration: the weakest incumbent in the catalogue

PFAS in food packaging — grease-proofing on paper and board — is one of the
most regulated PFAS applications in existence. The molecular endpoint
underneath it is migration, and migration modelling is thoroughly developed.

**The two quantities every migration calculation needs:**

- **D(P)**, the diffusion coefficient of the migrant in the polymer
- **K(P,F)**, the partition coefficient of the migrant between packaging and
  food

**And here is the striking part.** The incumbent model for D — Piringer's
AP-value concept, which is the regulatory standard, validated in an EU project
and embedded in compliance software — predicts the diffusion coefficient from
**the migrant's molecular weight and a polymer-specific constant.** That is
it. The model is explicitly described as determined by polymer mobility, *the
size of the migrant*, and temperature.

**That is the weakest incumbent anywhere in this document.** ECOSAR at least
uses logKow within a chemical class. The Chen membrane model uses fluorinated
carbon number. The TTR QSARs use several descriptors. Piringer uses molecular
weight.

Any genuine structural information should improve on it. For fluorinated
migrants that argument is sharper still, because a perfluoroalkyl chain and a
hydrocarbon chain of the same molecular weight have very different
cross-sections, stiffness and cohesive energy — and molecular weight cannot
see any of that. A C8 perfluoroalkyl acid and a C16 hydrocarbon acid are near
in mass and nothing alike in diffusion behaviour.

**And K(P,F) is a partition coefficient**, so logKow and logKow-adjacent
features have a direct claim on the second half of the model.

**Caveats:**

- The regulatory models are deliberately **conservative, not accurate**. One
  survey notes the Piringer model overestimates migration in 95% of cases, by
  design — AP values are set at an upper limit defined statistically to avoid
  underestimating. So "beating the incumbent on accuracy" is a slightly odd
  claim against a model that was never optimised for accuracy. The honest
  framing is prediction of measured D, not of regulatory D.
- Diffusion coefficients are **polymer-specific**, so the label is a
  migrant-polymer pair, not a molecule. That needs a polymer term, as with
  pooled fish species.
- The count of *fluorinated* migrants with measured D or K is **unknown** and
  is the deciding number. Underlying data banks of diffusion coefficients for
  low-molecular-weight organics in polyethylene exist and were used to derive
  the AP values, so a compilation is there to be found.

**Verdict: pursue.** This is the direct answer to the coatings-and-paper
challenge: the valuable molecular endpoint in food-contact applications is a
diffusion coefficient and a partition coefficient, both modelled, with a
molecular-weight-only incumbent.

### What stands from the earlier dismissal, and what does not

**Withdrawn:** that coatings, adhesives, textiles and paper have no molecular
endpoints. They have at least two — solubility parameters and migration
coefficients — and both are routinely modelled.

**Stands:** that *performance* ratings in those sectors are formulation
properties. Wash fastness, oil-repellency grade, peel strength and stain
resistance depend on cure, substrate and surface structure. And the Round 17
finding stands separately on its own evidence: contact angle and surface
energy are structure-insensitive because fluorinated segments segregate to the
interface and saturate the property.

So the corrected picture for these sectors is: **the performance endpoints are
out, the formulation-chemistry endpoints are in.**

### The revised failure-mode taxonomy

Round 17 named four ways an application endpoint fails. This round adds a
fifth, which is mine rather than the data's:

1. Too few fluorinated compounds.
2. Formulation-level rather than molecular.
3. Wrong material class — bulk fluids, foreign elements. *Polymer size is not
   in this category.*
4. Structure-insensitive — the property does not vary with the molecule.
5. **Searched at the wrong level of abstraction.** Looking for "a textile
   endpoint" finds formulation data; looking for "what a formulator computes"
   finds a solubility parameter. Four sectors were closed on this error.

### Still unsearched

PFPE lubricants, fuel-cell membranes, photolithography and photoacid
generators, semiconductor coolants and etch gases, mining flotation, oil and
gas, cosmetics, medical devices, photovoltaic backsheets. Given what this
round found, each should be searched for its underlying molecular quantity
rather than its performance metric.


---

## Round 19 — OPERA: 1,186 experimental fluorinated logP values, and twelve more endpoints

Status: **VERIFIED**. Downloaded, parsed and counted locally. Extracted
subsets in `reports/opera/`. Scripts `scripts/opera_scan.py` and
`scripts/opera_extract.py`.

### The threshold correction that made this round possible

Nate: *"remember our ML models are meant for any fluorinated molecules. And
they are additional features we can use when fine tuning. So as long as we
have a starting set of data with targets we can work with them."*

Eighteen rounds applied a gate of 30–50 fluorinated compounds with
experimental labels, on the assumption that the test is a standalone
fluorinated model. If the DFT features are **appended during fine-tuning** to
a baseline trained on a large general set, the gate is wrong: a big
mostly-non-fluorinated base plus a modest fluorinated slice is exactly the
right shape. Several earlier verdicts were made against the wrong test.

### What OPERA is

The EPA's open QSAR application (`github.com/NIEHS/OPERA`, MIT licence). Its
value here is not the models but the **curated experimental training data**
behind them, derived from the PHYSPROP database through a published curation
and QSAR-ready standardisation workflow, and shipped in the repository as
`OPERA_Data.zip` (78.7 MB) — SDF files with structures attached.

Thirteen physicochemical and environmental-fate endpoints plus several ADME
ones. These are the properties a formulator or an exposure modeller actually
looks up, which makes them the molecular layer underneath the coatings,
packaging and fate applications.

**Every record carries a structure, a DSSTox ID, a CAS, an InChIKey, the
property value, a literature reference, and a train/test flag.** The 2.9
update files add a `pub_source_name` column — provenance per row, naming
PubChem, OChem, ChemicalBook or Sander as the source. Provenance tracking is
the thing that was missing from nearly every other source in this catalogue,
and whose absence nearly turned the Henry's law entry into a comparison of one
model against another.

### The fluorinated subsets, counted

Fluorine counted from the SDF atom block, where the element symbol occupies a
whole field — so F is distinguished from Fe exactly, with no toolkit needed.

| endpoint | unit | total | **fluorinated** | references | range | SD |
|---|---|---|---|---|---|---|
| **LogP** | log units | 13,963 | **1,186** | **121** | −1.89 to 8.20 | 1.58 |
| **MP** melting point | °C | 8,698 | **627** | 602 | −183.65 to 400 | 114.9 |
| **BP** boiling point | °C | 5,434 | **470** | 417 | −128 to 370 | 78.7 |
| **WS** water solubility | log molar | 5,269 | **330** | 74 | −9.98 to 1.19 | 2.19 |
| **VP** vapour pressure | log mmHg | 2,819 | **234** | 67 | −12.05 to 9.48 | 4.71 |
| FU plasma fraction unbound | fraction | 1,613 | 171 | 171 | 0 to 1 | 0.28 |
| pKa | pKa units | 6,503 | 115 | 78 | −6.93 to 18.46 | — |
| **AOH** atmospheric OH rate | log cm³/molecule·s | 692 | **96** | 86 | −16.22 to −10.19 | 1.25 |
| Clint hepatic clearance | log | 551 | 66 | 66 | −7.00 to 2.37 | 3.41 |
| KOC soil adsorption | log | 728 | 48 | 7 | 1.08 to 5.86 | 1.38 |
| HL Henry's law | log atm·m³/mol | 697 | 38 | 15 | −11.74 to 1.31 | 3.22 |
| RT retention time | min | 97 | 27 | 27 | 1.38 to 32.65 | 8.74 |
| BCF bioconcentration | log | 626 | 14 | 14 | 0.40 to 4.35 | 1.11 |
| KM fish biotransformation | log | 541 | 14 | — | field empty | — |
| KOA octanol/air | log | 270 | 1 | 1 | — | — |

Not yet scanned, all over 100 MB: LogP was scanned; CATMoS acute toxicity
(~50,000 records), CERAPP estrogen receptor and CoMPARA androgen receptor
remain.

### U1 — LogP: the find of the session for the logKow model

**1,186 fluorinated compounds with experimental octanol–water partition
coefficients, from 121 independent references.**

Put that against where this stood two days ago. The audit established that the
logKow model's only experimental benchmark was **Endo 2023's nine measured
values**, and that the K_AW and K_OA figures in the same paper were predicted
rather than measured. The logKow model has been running on nine validation
points.

This is 1,186. A hundred and thirty times more.

- range −1.89 to 8.20, SD 1.58 — ten orders of magnitude in partition
  coefficient
- 121 references, so the independent-cluster count is high
- structures, CAS, InChIKey and DSSTox IDs on every row
- train/test split flags already assigned by EPA, so his results are directly
  comparable to the published OPERA model
- **incumbent named and published**: OPERA's logP model is a weighted kNN on 9
  descriptors, trained on 10,531 chemicals with 3,510 held out. A concrete,
  regulatory-grade target to beat on the fluorinated subset.

**Verdict: this is the first thing to run.** It directly validates the model
that half the catalogue's other targets depend on.

### U2 — The volatility and solubility trio: MP, BP, VP, WS

627 / 470 / 234 / 330 fluorinated compounds respectively, all with large
reference counts (602 and 417 for MP and BP). These are the core formulation
and fate properties.

- **Vapour pressure** spans **21 orders of magnitude** (−12.05 to 9.48 log
  mmHg) with 234 fluorinated compounds. Round 13 recorded fluorinated vapour
  pressure as "10–35 compounds, below threshold" on the strength of
  Bhhatarai & Gramatica. That verdict is **withdrawn** — it was 234 all along,
  in a file that was open the whole time.
- **Water solubility** likewise: 330 fluorinated compounds over 11 log units,
  against the same earlier "10–35" claim.
- MP and BP are governed by packing and cohesive energy rather than by any of
  the seven models directly, so the mechanistic claim is weak. But they are
  the largest fluorinated sets available and are natural **multi-task
  companions** — a model trained jointly on MP, BP, VP and WS shares the
  cohesive-energy physics, and logKow and logKaw are themselves partition
  quantities built from the same.

### U3 — AOH: an independent check on the BDE route

96 fluorinated compounds with experimental atmospheric hydroxylation rate
constants from 86 references, spanning six orders of magnitude.

This is the same endpoint as AtmVOCkin (289 fluorinated compounds) but
independently curated from a different source, which makes it something the
catalogue has almost none of: **an external validation set for a target
already on the shortlist.** Train on AtmVOCkin, test on OPERA AOH, and the
transfer is a genuine test rather than a resplit.

Hydrogen abstraction rate depends on C–H bond strength, so this is the BDE
model's actual job.

### U4 — HL: cross-checking the Henry's law entry

38 fluorinated compounds with experimental Henry's law constants, 15
references — and the 2.9 update file is named
`HL_2.9_update_checked_sander_chemicalbook_log10_atm_m3_mol.xlsx`, meaning
**EPA cross-checked their Henry's law data against Sander's compilation**, the
same source Round 16 extracted 114 measured fluorinated species from.

That overlap is useful in a specific way. Two independent curations of the same
underlying measurements give an **external estimate of the label noise floor**
— compare the two sets on their shared compounds and the disagreement is the
inter-curation scatter. This matters because of the limitation below.

### The limitation, stated plainly

**OPERA has no within-dataset replicates, so no noise floor can be measured
from it.** The curation collapsed each chemical to a single value, which is
correct for training a model and removes the only direct estimate of label
precision. Every other VERIFIED entry in this catalogue has a measured floor —
0.041 for Degitz hTTR, 0.254 for Sander measured, 0.390–0.406 for ECOTOX.
OPERA has none.

Two routes to one anyway, in order of preference:

1. **Cross-source comparison on shared compounds** — OPERA HL against Sander
   measured; OPERA logP against any independent logP compilation. The
   disagreement between two curations of the same literature bounds the floor
   from above.
2. **The 2.9 update files**, which carry `pub_source_name` per row and in
   places multiple sources per chemical.

Until one of those is done, the MDE for any OPERA endpoint is uncalibrated,
and that should be stated in any write-up rather than quietly assumed small.

Two smaller caveats: the KM field is empty in the SDF and its 14 fluorinated
compounds carry no values; KOA has exactly **one** fluorinated compound, which
is a real disappointment since octanol–air partitioning is logKaw-adjacent.

### Withdrawn verdicts

| earlier claim | round | corrected |
|---|---|---|
| fluorinated vapour pressure: 10–35 compounds | 13 | **234** |
| fluorinated aqueous solubility: 10–35 compounds | 13 | **330** (log molar) |
| logKow has only 9 experimental validation points | audit | **1,186** |
| "no more open-source databases for coatings-relevant endpoints" | implied | **wrong — OPERA is thirteen of them** |

The last one is the one worth sitting with. OPERA is EPA's flagship open QSAR
resource, it has been public since 2018, it covers exactly the
physicochemical endpoints this project needs, and eighteen rounds of searching
did not surface it — because the searches were aimed at applications and
toxicological endpoints rather than at physicochemical property compilations.

### What this does to the shortlist

| model | best target before Round 19 | best target now |
|---|---|---|
| logKow | ECOTOX BCF (85), fish LC50 (165) | **OPERA LogP, 1,186 experimental, 121 refs** |
| logKaw | Sander measured (114) | Sander (114) + OPERA HL (38) for cross-validation |
| BDE | AtmVOCkin (289) | AtmVOCkin (289) + **OPERA AOH (96) as external test set** |
| dipole | Degitz hTTR (75) | unchanged; Hansen δP still to be counted |
| HOMO–LUMO | AtmVOCkin, hTTR | unchanged |
| ox/red potential | battery, conditional | unchanged — still the gap |

Four endpoints with over 200 fluorinated experimental compounds now exist
(LogP 1,186, MP 627, BP 470, WS 330, VP 234), where before this round the
largest was AtmVOCkin at 289 and the largest with a measured floor was
ECOTOX fish LC50 at 165.


---

## Round 20 — Two agent sweeps, independently verified

Status: **VERIFIED** for everything I downloaded and counted myself (marked ✓);
**REPORTED** for what remains unfetched. Both agents were blocked by their
sandbox proxy on `zenodo.org`, `huggingface.co`, `trc.nist.gov` and
`www.ebi.ac.uk`, so I re-pulled their top leads through routes that work —
GitHub from the sandbox, everything else from Nate's machine, which had
already proved it can reach Zenodo.

I checked the agents' counts rather than relaying them. Where I could verify,
**they were accurate**: RadonPy 137/1,077 and Hansen's ≥3F/≥5F splits matched
exactly, and SurfPro's 51 fluorinated matched to the compound.

---

### V1 ✓ — PolyOmics PFAS.csv: 3,995 fluorinated polymer structures

**The largest fluorinated property set in this entire catalogue**, by a factor
of three over OPERA logP. Also entirely computed, which decides how it can be
used.

- `huggingface.co/datasets/yhayashi1986/PolyOmics`, file `PFAS.csv`, 14.4 MB,
  **CC BY 4.0**, RadonPy Consortium.
- **5,810 rows, 3,995 unique structures**, 259 columns.
- **Zero rows contain no fluorine** — the PFAS label is honest, unlike most
  "PFAS" datasets.
- Fluorine per structure: median 3, range **2 to 19**.

Target columns carrying values, verified:

| property | rows | range |
|---|---|---|
| static dielectric constant | 5,810 | 1.025 to 147.5 |
| density | 5,810 | 0.967 to 2.159 |
| refractive index | 5,730 | 1.257 to 2.306 |
| dielectric constant (DC) | 5,730 | 1.623 to 148.6 |
| thermal conductivity | 5,396 | 0.076 to 9.643 |
| **sp_ele** (electrostatic cohesive energy) | 3,595 | 0.553 to 37.25 |
| **sp_vdw** (dispersion cohesive energy) | 3,595 | 6.405 to 18.26 |
| sp_ced / sp_total | 3,595 | 42.4–1477 / 6.51–38.43 |

**Why sp_ele and sp_vdw matter.** They are the computational analogue of
Hansen's δP and δD — cohesive energy density decomposed into electrostatic and
dispersive parts. The dipole model has a near-direct claim on sp_ele, and the
HOMO–LUMO gap an indirect one on sp_vdw via polarisability. The Hansen
experimental set has **38** fluorinated compounds at ≥3 F. This has **3,595**.
Ninety-five times larger for the same physics.

**The leakage hazard, confirmed by inspection and serious.** The file carries
**89 columns beginning `qm_`**, including `qm_homo_monomer1`,
`qm_lumo_monomer1`, `qm_dipole_x/y/z_monomer1` and
`qm_polarizability_monomer1`. Those are the exact quantities four of Nate's
seven models predict, computed by the same pipeline that produced the targets.
Appending his predictions of HOMO–LUMO gap and dipole to a target derived from
that pipeline is circular, and would produce an inflated result that means
nothing.

Two legitimate uses, and they must not be mixed:

1. **Drop every `qm_` column** and treat it as a pure SMILES → property task.
   Then his features are a fair test — can cheap ML surrogates recover what
   the expensive QM step contributed?
2. **Keep the `qm_` columns as a ceiling reference.** Train once with the true
   QM values and once with his predictions of them. The gap between the two is
   a direct measurement of how much his models' error costs on a downstream
   task. That is arguably a more interesting experiment than the ablation.

**Verdict: pursue, with the leakage handled explicitly.** It is computed data,
so it validates the *pipeline*, not the chemistry. Pair it with the Hansen
experimental set for the real-world check.

### V2 ✓ — SurfPro: the best-provenance surfactant set, with a licence problem

- `github.com/BigChemistry-RobotLab/SurfPro`, file `surfpro_literature.csv`.
- **1,503 rows = 1,503 unique SMILES.** No record inflation.
- **51 fluorinated, 49 with ≥5 F.** Minimum is 4 F — consistent with the
  earlier audit finding that SurfPro holds nothing below 4 fluorines.
  Distribution: 4F(2), 8F(1), 9F(7), 11F(4), 12F(1), **13F(15)**, 15F(4),
  17F(9), 21F(1), 26F(7). These are genuine fluorosurfactants.
- **Per-value reference columns** — `Ref_CMC`, `Ref_AW_ST_CMC`,
  `Ref_Gamma_max`, `Ref_Pi_CMC`, `Ref_Area_min`, `Ref_pC20`, plus `SubRef_*`,
  all DOIs. **189 distinct references.** This is the best label provenance
  found in any surfactant source.
- Endpoints (total / fluorinated): pCMC 1,359/50, γ_CMC 932/18, Γmax 700/18,
  Area_min 679/18, Π_CMC 707/6, pC20 636/6. `Temp_Celsius` on 1,345 rows.
- CMC spans **6.8 orders of magnitude**.
- **Incumbent is ideal**: the paper's own RandomForest and Ridge baselines run
  on **ECFP/Morgan and RDKit fingerprints** — Nate's exact featurisation —
  with 10 fixed train/val folds in the repo. Use their folds and the ablation
  is honest and directly comparable.
- Mechanistic claim: strong. CMC is the free energy of transferring the tail
  out of water, so logKow is close to governing; the classic Klevens relation
  log CMC = A − B·n_C is a one-descriptor incumbent his model strictly
  generalises.

**The problem: licence is CC BY-NC-SA 4.0.** Non-commercial and ShareAlike.
Fine for a paper; a real constraint if the screening platform is ever
commercial or closed. **This needs deciding before work starts, not after.**

**Also: do not use `surfpro_imputed.csv`.** Those are the authors' own model
predictions filling missing cells.

### V3 ✓ — Hansen solubility parameters: MIT-licensed, 1,192 compounds

- `github.com/darjacvetkovic/HSP-predictions`, `data/HSP_SMILES.csv`, **MIT
  licence** — the cleanest licence in this round.
- **1,192 rows, 1,161 unique SMILES**, CAS on every row. Columns: CAS, smiles,
  δD, δP, δH.
- **63 fluorinated; 38 with ≥3 F; 18 with ≥5 F.** Includes perfluoropentane,
  trifluoroethanol, HFC/CFC refrigerants, trifluoromethyl aromatics.
- Dynamic range is **narrow** and this is the real limitation: δD 10.6–22.0 (a
  factor of two), δP 0–27.6, δH 0–42.7 MPa^½. Judge RMSE against that, not
  against a log-scale intuition.
- Published incumbents: δD R²=0.85/RMSEP 0.72, δP R²=0.82/RMSEP 2.10, δH
  R²=0.80/RMSEP 2.22, on **Mordred 2D (1,613 descriptors filtered to 869)** and
  graph models. Not a weak incumbent — this is a real contest.
- **Provenance is the thing to be sceptical about.** The paper calls these
  "experimentally determined at 298 K", but they are sourced from the HSPiP
  author's curated "standard" set, HSP are themselves *fitted* quantities
  (solvent-sphere regression, not instrument readings), and **there is no
  per-row provenance column.** Treat as a curated, partly-fitted compilation
  of untagged provenance. Also: the repo's two small auxiliary files are the
  ~195/~174-compound sets tracked in Round 18 — and one of them is from
  *molecular dynamics*, i.e. simulated. Use the 1,192 set, not those.
- Recommended framing: **predict δP and δD with the features appended, leave
  δH to the baseline**, and derive total δ from components rather than
  predicting it.

### V4 ✓ — RadonPy PI1070: smaller, same leakage, strongest mechanism

1,077 monomers, **137 fluorinated (12.7%)**, BSD-3-Clause. Verified
independently: F distribution 1F(7), 2F(2), 3F(13), 4F(1), 5F(6), **6F(72)**,
7F(4), 8F(5), 9F(2), 10F(1), 11F(2), 12F(17).

Carries per-property `_min`/`_max`/`_std`/`_count` columns from 1–5 MD
replicas — **an explicit uncertainty estimate per row, which is better
metadata than most experimental compilations.** And the same 14 `qm_` columns,
so the same leakage handling applies.

Refractive index follows from polarisability (Lorentz–Lorenz) and static
dielectric constant from dipole moment (Onsager/Kirkwood). Superseded by
PolyOmics on size, kept for the replicate uncertainty.

### V5 ✓ — Proton conductivity: good provenance, too few molecules

`CleanedConductivityDatabase.tsv`, Zenodo `10.5281/zenodo.14853828`, **CC BY
4.0**, pulled and counted.

- 2,454 rows — but **64 unique matrix molecules and 29 unique dopants.** The
  rows are temperature and composition sweeps.
- **43 distinct sources**, with a per-row `Source` column. Good discipline.
- Conductivity spans **12.9 orders of magnitude**; temperature 203–531 K, so
  temperature must be a feature.
- **Fluorinated: 8 unique matrices and 8 unique dopants.** Sixteen molecules.
  The matrices are real fluorinated superacids — triflic acid,
  bis(trifluoromethyl)phosphinic acid, trifluoromethylphosphonic acid, and
  perfluoroalkyl-triazole dicarboxylic acids at 9, 13, 15 and 17 fluorines.

**Verdict: do not plan a test.** Sixteen molecules is below threshold even
under the fine-tuning rule, because the base set is only 93 molecules. Logged
with its good provenance so it is not re-searched.

### V6 ✓ — OxPot: 15,238 molecules, zero fluorinated

A find of my own that the second agent did not have, and it is a clean
negative. `github.com/nkami/oxpot`, `oxpot.csv`, 2.8 MB, Apache-2.0.

- **15,238 rows, 15,238 unique SMILES**, with `homo` and `eox` columns plus
  InChI, PubChem CID and descriptors.
- **Zero fluorinated compounds.** None.

The set is amine and N-heterocycle chemistry — methylamine, aziridine,
vinylamine and relatives, capped at six heteroatoms and two
hydrogen-bond donors. It was assembled for hole-accepting energy-storage
molecules, and fluorine simply is not in it. `eox` also has only 2,214 unique
values across 15,238 rows, consistent with DFT at limited reported precision.

**Verdict: dead for fluorinated validation.** Decisive, and worth having
written down: the largest open oxidation-potential dataset in existence
contains no fluorine at all.

---

### The redox gap after all of this

Twenty rounds, two agent sweeps and three independent verifications. The
oxidation and reduction potential models still have **one** candidate with
experimental fluorinated data:

**W1 — Reduction potentials of perfluoroalkyl halides (REPORTED, not yet
pulled).** *Electrochemistry* 91(11), 2023; data at J-STAGE Data
`10.50892/data.electrochemistry.24541084`, **CC BY 4.0**.

- **45 entries**, essentially **100% fluorinated**: perfluoroalkyl iodides,
  bromides and chlorides; alkyl iodides and bromides; diiodo- and
  dibromoperfluoroalkanes; ester-substituted and vinyl-terminated
  perfluoroalkyl iodides.
- All measured, **one lab, one protocol** — linear sweep voltammetry at
  0.1 V/s, 0.1 M Bu₄NPF₆ in acetonitrile, Ag/AgNO₃ reference. Single-protocol
  data is *better* here than a compilation: no inter-study electrode scatter.
- Onset −0.44 to −1.69 V, peak −1.19 to −2.03 V. SI adds full Pt and
  glassy-carbon sets, roughly tripling the rows.
- **Zero incumbent.** No QSPR has been published on it.
- **The mechanism is the best in the catalogue for these two models.** This is
  *dissociative* reduction — the electron transfer breaks a C–I, C–Br or C–F
  bond — so the peak potential depends on the **BDE of the breaking bond**.
  Both the reduction potential model *and* the BDE model have a
  first-principles claim, and the BDE model is the strongest of the seven.
- **Honest caveat:** these are **irreversible** waves, so onset and peak
  potentials are kinetically shifted rather than thermodynamic E½ (the paper
  reports no half-wave potentials). A model predicting an adiabatic quantity
  will show a systematic offset. Fit an intercept; do not expect absolute
  agreement.
- No SMILES column, but 45 linear perfluoroalkyl species are trivially
  hand-coded.

**W2 — 592 experimental oxidation potentials (REPORTED, access problem).**
Zenodo `10.5281/zenodo.8203072`, CC BY 4.0, from **74 reports 1957–2014**,
−0.75 to 3.58 V. **155 of the 592 molecules have multiple literature entries**
— so a noise floor is measurable, which almost no redox source offers.

I checked the Zenodo record directly: **it holds exactly one file, a 2.6 GB
`OUTPUT_ALL_SAMPLES.tar.gz`.** The `grouped_dataset_acetonitrile_neutral.csv`
the agent described is inside that tarball, not a separate download. Fetching
2.6 GB for a small CSV is the cost of entry. Fluorinated count unknown and
probably low — literature CV in acetonitrile skews aromatic and amine.

**So the position is unchanged in substance and much better evidenced.**
Fluorinated electrochemistry is measured compound-by-compound in synthetic
methodology papers and is not compiled anywhere. The 45-compound halide set is
the only experimental fluorinated electrochemical data that exists in open
form, and it is a validation set, not a training set. The Round 12 conclusion
stands: **for these two models the data has to be generated, not found.**

### Dead ends confirmed by the agents, recorded so they stay closed

- **Critical surface tension / Zisman plots on smooth films** — no compilation
  exists, only scattered single-system studies, and values are
  film-preparation dependent.
- **Work of adhesion** — no compilation, and it is a two-body property
  (per substrate pair), so not a single-SMILES label at all.
- **Diffusion coefficients in polymers (the Piringer route)** — no
  machine-readable compilation; the one real pp-LFER/QSPR paper
  (`10.1016/j.jhazmat.2020.122085`) is paywalled. The opportunity is real
  because the incumbent is molecular weight alone; the blocker is data
  availability. Worth one targeted follow-up.
- **PFPE lubricant properties** — viscosity index, traction coefficient and
  oxidative stability are rig measurements on formulations, not molecular
  quantities. Patents only. The salvageable molecular endpoints are viscosity
  and decomposition onset, from ThermoML and OpenPoly respectively.
- **Mining and ore flotation** — no dataset. Adsorption free energy at a
  mineral interface is per-surface, not per-molecule, so not a well-posed
  single-molecule label.
- **Plasma etch rate, selectivity, outgassing** — the open data is indexed by
  process conditions and substrate. Etch rate is a property of the plasma.
- **Dielectric breakdown and thermal endurance** — best source has
  experimental breakdown on **14 commercial films**, with its
  13,000-polymer dielectric values ML-predicted. Morphology- and
  thickness-dependent. PV backsheets and wire coatings: abandon.
- **Photoacid generators** — 1,353 onium salts, but the labels are *computed*
  HOMO/LUMO energies, and the dataset is not public. Doubly dead.
- **Methanol permeability, ion-exchange capacity** — no dataset. IEC is
  stoichiometric arithmetic from the repeat unit and needs no model.
- **D3TaLES** (43,168 structures, 31,583 oxidation profiles) — almost entirely
  DFT, with only "a few dozen experimental molecules". **Not an endpoint, but
  a credible pretraining base for the redox models** — a different use worth
  keeping.
- **CEMP platform** — ~376,000 entries of which ~320,000 are AI-predicted.
  Use only the curated OpenPoly experimental export.
- **ChEMBL fluorinated subset** — deprioritised on judgement rather than
  access: pKi/pIC50 is a protein-binding free energy, none of the seven models
  has a direct claim except logKow, and logKow is already the most-used
  descriptor in QSAR, so the incumbent is saturated. The densest documented
  entry point is the aminergic GPCR fluorine-SAR analysis — **2,457 unique
  fluorinated compounds across 1,554 target-based FSAR sets** from ChEMBL 26,
  with 5-HT1a, 5-HT2a and D2 the densest single targets. The compiled set is
  not published for download.

### Two cross-cutting cautions from the agents, both worth keeping

**1. Possible circularity in logKaw.** Kaw ≈ P_vap/(S·RT). If the logKaw model
was trained on data derived from vapour pressure and aqueous solubility, then
claiming a win on OPERA's VP (234 fluorinated) or WS (330 fluorinated) sets
could be circular. **Audit the logKaw training set's provenance before
claiming anything on a volatility endpoint.** This directly affects two of the
Round 19 finds.

**2. Reference count, not row count, bounds the claim.** PolyOmics (3,995
structures), PI1070 (1,077) and Hansen (1,192) each rest on effectively **one**
source campaign. SurfPro's 189 distinct studies and OPERA logP's 121 are the
only genuinely multi-study fluorinated sets in the whole catalogue. Any
cluster-level bootstrap should treat a single-campaign dataset as K≈1 for
anything that varies by laboratory or method.

### Unexamined leads worth one more pass

- **NIST ThermoML via ThermoPyL** (`github.com/choderalab/ThermoPyL`) — the
  IUPAC XML standard behind *J. Chem. Eng. Data* and *Fluid Phase Equilibria*,
  where **every datum carries its source article, author-reported uncertainty
  and measurement method.** Structurally incapable of silently mixing QSPR with
  measurement — the best provenance available anywhere. The dielectric slice is
  thin (432 conditions over 45 compounds in one published filtering) but
  viscosity and boiling point should be much larger, and it is the only
  credible route to PFPE viscosity. **Needs a ThermoPyL sweep filtered on
  fluorine.**
- **NIST ILThermo (SRD 147)** — fluorinated-anion ionic liquids (PF₆⁻, BF₄⁻,
  NTf₂⁻, triflate) with measured viscosity, conductivity and density. Would be
  fluorine-dense. But it "contains all experimental **and estimated** data",
  and whether provenance is flagged per row is unknown.
- **OpenPoly** (`huggingface.co/datasets/cooperzvegintzov/OpenPoly`, CC BY 4.0)
  — experimental polymer Tg, Tm and **Td (decomposition onset)** with PSMILES.
  **Td is the one polymer endpoint where BDE has a direct claim** — decomposition
  onset is set by the weakest bond. Fluoropolymer count unknown.
- **BigSolDB 2.0** (`10.5281/zenodo.15094979`) — reported as 103,944
  experimental solubility values for 1,448 compounds in 213 solvents from
  **1,595 peer-reviewed articles**. If accurate, the best reference count
  anywhere in this catalogue. Unverified, fluorinated count unknown.
