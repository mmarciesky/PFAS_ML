# Round 2 — Corpus-first sweep. Endpoint as output, not input.

Agent report, 2026-11-25. Six corpora opened and counted (VERIFIED), five named and
blocked (REPORTED), one community with no corpus at all. RDKit `[#9]` substructure
throughout.

---

## 0. Calibration against our own prior figures (Rule 8)

| Prior claim | This agent's count | Verdict |
|---|---|---|
| 14,000-compound logP set is 8.5% fluorinated | `LogP_QR.sdf`, 13,963 records, 1 unparseable, **1,186 nF>0 = 8.49%** | **Confirmed exactly** |
| Dual-SMILES-column gap (1,322 vs 1,300 on a permeability file) | `LogP_2.9_update.csv`: `Original_SMILES` 311 fluorinated, `Canonical_QSARr` 303 | **Reproduced on a second file** — the QSAR-ready column strips fluorine-bearing counterions here too |

The prior sweeps' arithmetic holds.

---

## 1. nmrshiftdb2 ¹⁹F subset — VERIFIED — the densest fluorinated corpus in the project

**Yes, a ¹⁹F chemical-shift corpus exists.**

- `/home/claude/opera/data_x/dl_19f/repo/nmrshiftdb2withsignals_fl.sd`, 1.77 MB, cloned from
  `https://github.com/stefhk3/nmr-predict-small-quantity` — **the file is named `_fl.sd`,
  not `_19f.sd` as the paper says.**
- **Endpoint: ¹⁹F chemical shift, ppm.** Range −361.0 to +865.0, median −82.5.
- **Three numbers:** 957 records · 954 parsed compounds (3 RDKit failures) · 1,053 spectra
  (950 molecules with 1, 81 with 2, 18 with 3, up to 6) · **5,835 individual signal
  entries** (5,359 numerically parseable) · references not per row, only `nmrshiftdb2 ID`.
- **nF>0: 954/954 = 100%. Mean 5.64 F per molecule. Mean F/heavy atom = 0.402. Median 12
  heavy atoms.** No over-count risk — small molecules, not 98-atom polymers. F-count
  histogram broad: 103 mono-F, 104 di-F, 180 tri-F, up through 12+.
- **Provenance per row, unusually good:** Temperature (834 at 298 K, 35 unreported), Field
  Strength, Solvent (726 CDCl₃, 19 neat, 13 CCl₄, 5 CF₂ClCFCl₂, 58 unreported), Assignment
  Method (644 full 2D-assignment chains, 188 "Unreported", 23 "Unknown", 14 "1D shift
  positions"). **Three records are DFT-computed, not measured** — nmrshiftdb2 IDs 10023506,
  10023518, 30000881, flagged by `NMRModel`/`NMRBasisSet`/`GeomMethod`/`Program` properties
  present on those three only. **Field-strength values carry 13 decimal places
  (141.5094416011653 MHz) — back-computed from the ¹H frequency, not reported.**
- Structures: machine-readable molfile blocks **with per-atom signal assignment**. Neutral
  small molecules. **Licence: paper CC BY 4.0, nmrshiftdb2 open, but the repo carries no
  LICENSE file — flag.**
- **Models (Rull & Kuhn, J Cheminform 2023, 15:114):** MPNN vs a 2019 GCNN vs HOSE-code
  substructure lookup. Split 75:25 random on structures, **no validation set**; 4-fold CV
  for hyperparameters; learning curve at n = 100/250/500/957. At full size: MPNN MAE 9.77 /
  RMSE 27.95 ppm · 2019 GCNN 57.82/61.86 · **HOSE codes 7.38/23.33 — the dumb substructure
  lookup beats both neural models at every training size.** Same pattern as the bee-toxicity
  set where plain fingerprints beat every pretrained model. The Discussion quotes MAE 9.95
  against Table 6's 9.77 — internal inconsistency.
- **A larger ¹⁹F corpus exists but is not public:** UEA/SMASH 2026 poster,
  "Structure-to-Shift Prediction for ¹⁹F NMR", trained on ~15,000 proprietary assigned
  structures; tested on 795 nmrshiftdb2 molecules / **4,599 ¹⁹F annotations** after removing
  overlap; GCNN MAE 5.98, MedAE 2.96 ppm; Modgraph HOSE MedAE 2.89. CC BY 4.0 at
  `https://research-portal.uea.ac.uk/files/249251765/SMASH_Poster_2026.pdf`. Their
  795/4,599 and our 957/5,835 bracket the public corpus.
- **Third:** FluoBase ships a ¹⁹F GCN trained on ~3,376 experimental shifts, MAE 3.636 ppm.

---

## 2. nfml — ferroelectric nematic liquid crystals — VERIFIED — 70.1% fluorinated

- `https://github.com/123cpb/nfml`, MIT. Full data incl. unpublished in-house measurements
  at `https://doi.org/10.5518/1798` (Leeds, not fetched).
- **Endpoint: full phase-transition sequence as a text string** ("K 61.4 N 65.8 I"), mean
  2.4 numeric temperatures per row, 1 row with none. **Needs parsing; there is no numeric
  endpoint column.** 462 of 816 rows mention the N_F phase.
- **Three numbers:** 816 records · **799 distinct SMILES** · **71 references** (every row
  carries a DOI).
- **nF>0: 572/816 = 70.1%.** Mean 4.54 F among fluorinated; mean F/heavy 0.122; median 35
  heavy atoms. Modal F-count is 6 (99 molecules) — **–CF₃/–OCF₃/polyfluoroaryl designs, not
  long perfluoroalkyl chains.**
- **Rule 1 trap, live:** `Set_A_random_split.xlsx` (257 rows, 95.7% F) and
  `set_B_scaffold_split.xlsx` (676 rows, 91.3% F, columns `NF_TEMP_K`, `NF_TEMP_C`) are
  **100% model output on VAE-generated candidates** — zero SMILES overlap with the measured
  list, and the authors' own `NF_TEMP_K_is_ood` column flags **602 of 676 as
  out-of-distribution.** Anyone ingesting those two files by filename gets 933 rows of GNN
  predictions with no measurement behind them. **The measured file is
  `nf_list_shareable.csv` only.**
- **Models:** GAT/GATv2/GIN/GCN/GatedGraph/TransformerConv + XGBoost on scikit-fingerprints
  (mordred, MAP, atom-pair, layered, RDKit, autocorr); modified MGVAE for generation.
  Iteration 1: repeated 5-fold ×3. Iteration 2: random and scaffold splits + Optuna.
  **Scaffold split: GATv2 precision 75% / recall 72%; XGBoost 86%/60%; several scaffold
  regressors discarded for negative R².** Random-split GNNs reported >75% precision / >90%
  recall — **a 20-point collapse under scaffold splitting.**
- Rule 5: **BOTH.** Fluorinated incumbent criterion is a wide N_F range with high
  polarization; the corpus also holds **244 non-fluorinated N_F candidates measured the same
  way.**

---

## 3. Liquid-Crystal-Predictor — VERIFIED — and it contradicts the premise twice

- `https://github.com/WULAB-SJTU/Liquid-Crystal-Predictor`, MIT. **The authors explicitly
  refused LiqCryst 2.1 over redistribution terms** and curated from literature + supplier
  catalogues (Synthon Chemicals), with PubChem decoys.
- **Endpoints:** LC/non-LC class · **melting temperature (°C)** · **clearing temperature
  (°C)**, i.e. nematic–isotropic transition. Heating-direction only. Subtype: rod-like 745,
  bent-core 394, discotic 117.

| Slice | Records | Distinct SMILES | nF>0 | Density |
|---|---|---|---|---|
| LC/non-LC combined | 11,334 (9,066 train + 2,268 test) | 11,329 | 2,069 | 18.3% |
| — real LC molecules only | 1,256 | — | **345** | **27.5%**, mean 4.30 F, median 29 heavy atoms |
| — PubChem non-LC decoys | 10,078 | — | 1,724 | 17.1% |
| Melting T | 814 | 814 | **238** | **29.2%** |
| Clearing T | 671 (535 train + 136 test) | 671 | **51** | **7.3% / 8.8%** |

**This contradicts the brief twice.**
(a) Liquid crystals were listed as a presumed-dense community; their clearing-temperature
slice is **7.3% fluorinated — below the 8.5% logP set cited as a middling case.**
(b) The thesis was that density tracks the community's intended domain. **Sharper version
from inside one corpus: it tracks which endpoint column is populated — 29.2% on melting T,
7.3% on clearing T, same curation effort, same authors.**

**nF>0 over-count, live:** the clearing-T set's fluorinated half has median 66 heavy atoms
and includes four discotics with **nF = 16, 54, 54 and 78 on 85–174 heavy atoms** — literal
C₆F₁₃/C₈F₁₇ perfluoroalkyl chains esterified onto triphenylene cores, with measured clearing
points 55/150/159/171 °C. Excluding those four, the slice's mean F-count falls from 7.51 to
~2. **Those four are PFAS by substructure carrying a measured thermal endpoint** —
PFAS-ROUTE incumbents; the non-fluorinated 496 are the alternatives on the same endpoint.

**Provenance: dataset-level only.** No reference, DOI or method column in any of the eight
data files, including the `raw_data/*.xlsx` originals.

**Models:** classification = majority-vote FNN+XGBoost+SVM on Morgan r3/2048, test 252 LC
molecules, recall 98.8% (249/252), precision 88.6% · T_melt = RF+Chemprop weighted 6:4,
R² 0.866, MAE 10.18, RMSE 13.42 · T_clear = Chemprop alone, R² 0.851, MAE 10.49 °C. 20%
hold-out, 5-fold CV on the rest. **Out-of-distribution test on 10 unconventional LCs: MAE
19.6 °C (T_melt) and 15.0 °C (T_clear) — roughly double, and reported only over correctly
classified cases.**

---

## 4. CALiSol-23 — VERIFIED — 69.8% fluorinated rows, and the paper's own range is wrong

- **CSV reachable despite the DTU/figshare host:**
  `https://raw.githubusercontent.com/Pele0599/CALiSol-23/main/CALiSol-23%20Dataset.csv`.
  Archival `https://data.dtu.dk/articles/dataset/CALiSol-23/24559960`, DOI
  10.11583/DTU.c.6929599.v1. **Data CC BY 4.0, code MIT.**
- **Endpoint:** ionic conductivity `k` in mS/cm, with T (194.15–477.42 K), salt
  concentration, and a 38-column solvent-fraction vector.
- **Three numbers, and Rule 4 bites hard:** **13,825 rows · 6,113 distinct formulations ·
  259 distinct salt+solvent-blend combinations · ~50 distinct chemicals (12 salts + 38
  solvents) · 27 references.** A "13,825-point electrolyte dataset" is **fifty compounds**
  crossed with concentration and temperature.

**Contradictions found in the published description:**
1. The paper says 14 salts, Table 2 lists 13. **The truth is 12 chemicals.** The CSV has 14
   salt strings: `' LiBPFPB'` with a leading space (279 rows) is the same salt as
   `'LiBPFPB'` (39 rows), and **`LiTFSI` (153 rows) and `LiN(CF3SO2)2` (90 rows) are the
   same compound under two names.** Grouping by the salt string gets four phantom salts and
   splits two real ones.
2. The paper reports the conductivity range as 0 to 38.1 mS/cm. **27 rows are negative**
   (min −0.1725 mS/cm) and 5 are exactly zero. The negatives come from 5 distinct DOIs.

- **nF>0: 9,647/13,825 rows = 69.8% carry a fluorinated salt; 8 of 12 salts are
  fluorinated** — LiPF₆ 4,760 · LiBF₄ 2,951 · LiAsF₆ 1,464 · LiBPFPB 318 ·
  LiTFSI/LiN(CF₃SO₂)₂ 243 · LiCF₃SO₃ 145 · LiFSI 19 · LiTDI 13 · LiPDI 13. Fluorinated
  solvents additionally: TFP 541 rows, FEC 42, Freon 11 33.
- **Provenance: per-row DOI and nothing else.** No cell type, method or purity column.
  **All values were digitised from published plots with WebPlotDigitizer** — not read from
  tables, not measured by the authors. This shows up exactly like the 15.4-decimal-place
  polymer file: **mean 7.06 decimal places on `k`.** Units are mixed per row (mol/kg 10,589
  vs mol/l 3,236; solvent ratio w 10,805 / v 1,839 / mol 1,181) — **three unit systems in
  one column pair.**
- **No structures at all.** No SMILES, no CAS; salts and solvents are abbreviation strings.
  **The paper's Usage Notes refer to "provided SMILES strings" that are not in the file.**
- **Rule 5, the cleanest head-to-head in the sweep:** fluorinated incumbents (LiPF₆, 4,760
  rows; criterion conductivity plus Al-current-collector passivation) sit beside
  non-fluorinated alternatives on the identical endpoint — **LiBOB 3,699 rows, LiBMB 40,
  LiClO₄ 160. PFAS-ROUTE and PFAS-FREE-ROUTE in one file, one endpoint, one digitisation
  method.**

---

## 5. Doyle deoxyfluorination — VERIFIED — fluorination reaction yield

- `https://github.com/doyle-lab-ucla/ochem-data`, dir `deoxyF/`. Nielsen/Ahneman/Riera/Doyle,
  JACS 2018, 140, 5004.
- **Endpoint: deoxyfluorination yield, %.** Range 0–**106**, mean 40.4, 104 distinct values,
  43 true zeros, 1 decimal place. **Max above 100% means this is analytical (GC/NMR) yield,
  not isolated yield** — the non-radioactive analogue of the decay-corrected-vs-isolated
  warning.
- **Three numbers: 740 records · 46 compounds · 1 reference.** The 740 is exactly
  **4 bases × 5 sulfonyl fluorides × 37 alcohols** — a full factorial HTE plate.
- **nF>0 in the inputs: 5/5 fluoride reagents, 1/37 substrates, 0/4 bases = 6 of 46
  compounds.** But **every product is fluorinated by construction and the products are not
  in the file** — `smiles.csv` has only base/fluoride/substrate columns. **A structure-based
  model trained on this never sees a C–F bond it is predicting the formation of.**
- **Descriptors shipped by the authors** (recorded, per Rule 0): ECFP, MACCS, PFP, mordred,
  alvaDesc (full and variance-reduced), mol2vec, one-hot.
- Related, unopened: `https://pmc.ncbi.nlm.nih.gov/articles/PMC12422589/` ("Data
  Science-Guided Development of Deoxyfluorination Reagents").

---

## 6. B3DB — VERIFIED — logBB, with two provenance hazards

- `https://github.com/theochem/B3DB`. Compiled from 50 published resources; Sci Data 2021.
- Classification: **7,807 records / 7,807 distinct SMILES / 877 distinct reference strings;
  2 unparseable; nF>0 1,120 = 14.3%**, mean F/heavy 0.074, median 29 heavy atoms. Labels
  BBB+ 4,956 / BBB− 2,851.
- Regression (**logBB**): **1,058 records / 1,058 distinct SMILES / 474 reference strings;
  nF>0 163 = 15.4%**, mean F/heavy 0.124, median 26 heavy atoms. 258 distinct logBB values.
- **Hazard 1:** the `BBB+/BBB-` label is a binarisation of continuous data against a
  **per-row `threshold` column** — same family as the toxicity column where 250 of 772
  values were bin surrogates with the censoring in a different column. **Using the
  classification file without reading `threshold` mixes cut-offs.**
- **Hazard 2:** an undocumented `group` column with values A/B/C/D (classification
  1,058/3,621/3,077/51; regression 243/663/3/149). **Shape and silence match the MoleculeNet
  `Model`-column trap — re-splitting may leak.**
- Provenance is per row but as a pipe-concatenated multi-source list with duplicates inside
  single cells (`R2|R2|R8|R40|R2|R2|...`), so **"number of references" is not recoverable by
  counting the column.**

---

## 7. REPORTED / blocked — exact URLs

### C1 radiotracers — the community ranked first is the one with nothing to count

**Plausibly the densest fluorinated chemistry in existence and the least machine-readable.
No radiotracer corpus with structures and endpoints in a downloadable file was found.**

- **PETBD — the one to get.** "QSAR Prediction of BBB Permeability Based on Machine Learning
  upon PETBD: A Novel Data Set of PET Tracers", J Med Chem 2026, 69(2):944.
  `https://pubs.acs.org/jmcmar/article-abstract/69/2/944/5086663/` · PubMed
  `https://pubmed.ncbi.nlm.nih.gov/41494098/`. ACS refused; PubMed returned a stub; Europe
  PMC, Crossref, Semantic Scholar and EBI all 403 at the proxy. **Size, endpoints and
  availability unknown. Highest-value single fetch.**
- **RaDaP (Radiosynthesis Database of PET Probes)**, QST/NIRS Japan:
  `https://www.nirs.qst.go.jp/research/division/mic/db2/`. **~1,000 compounds as of March
  2012**, from 11 journals 2001–2011, plus Iwata's *Reference Book for PET
  Radiopharmaceuticals* (~1,400 references in the 2004 edition) integrated with permission.
  **Search-only web form, no bulk download, no API, no stated licence, no machine-readable
  structures**, and the site recommends Internet Explorer 6. Radiochemical yield, molar
  activity and decay-correction status are **not confirmed** on the landing page.
- **MICAD**: `https://www.ncbi.nlm.nih.gov/books/NBK5330/`. Prose chapters, no structure
  files, no table. **Not a dataset.**
- **Harvard PET Tracer Database (Steven Liang)**:
  `https://scholar.harvard.edu/stevenliang/pet-tracer-database` and `.../resource-3`.
  robots.txt unreachable; direct curl returned an empty JS shell. **Worth one browser look.**
- **"Machine Learning for Translation of Published Radiochemical Methodologies"**, J Nucl Med
  2021;62(suppl 1):13 — `https://jnm.snmjournals.org/content/62/supplement_1/13`. A
  text-mined corpus of published radiochemistry procedures; **the only
  radiochemical-yield-at-scale lead found.**

### C4/C6 — FluoBase, the fluorine-first database. Second-highest-value fetch.

- Paper (open): `https://pmc.ncbi.nlm.nih.gov/articles/PMC11816768/`, J Cheminform 2025,
  DOI 10.1186/s13321-025-00949-x. Site `https://fluobase.siochemdb.com` — **proxy 403.**
- **2,050 compounds** (1,810 fluorinated reagents in >20 classes: nucleophilic /
  electrophilic / radical; 240 fluorinated functional molecules: **natural products,
  refrigerants, anaesthetics, surfactants**; drugs and insulating gases planned).
  **7,373 property values · 1,208 references · 747 3D structures · 200 CCDC datasets.**
  **100% fluorinated by construction.**
- **Carries, as columns: homolytic and heterolytic bond dissociation energies, redox
  potential, Mayr electrophilicity and nucleophilicity parameters**, plus bp, mp, density,
  refractive index, solubility, stability, synthetic methods. Canonical SMILES, InChI,
  InChIKey, CAS. GraphQL + REST APIs; **no bulk download**; registration asked.
- **Licence: free for non-profit academic purposes only** — not an open licence. Paper
  CC BY-NC-ND 4.0.
- **This is the direct counterweight to the 290,664-value BDE database that contains no
  fluorine because its design space was C/H/O/N. Fluorinated BDE values do exist, compiled
  by the fluorine community, ~2,050 compounds deep.**

### C2 agrochemicals

- **NPIC Herbicide Properties Tool**: `http://npic.orst.edu/hpt/table.html`. Column headings
  confirmed: Active Ingredient · CAS · Water Sol (mg/L) · Vapour Pressure (mmHg) · log Kow ·
  pKa · **Foliar DT50 (days)** · **Soil Koc range** · **Aerobic soil DT50 range** · **GUS
  index**, grouped by soil type. **Table body is JS-loaded and empty to WebFetch**; host
  does not resolve from the container. **The underlying JSON/CSV endpoint is reachable from
  a browser's network tab — worth 30 seconds on Nate's machine.**
- **OpenFoodTox 3.0** (EFSA): `https://zenodo.org/records/19388272` (blocked), portal
  `https://www.efsa.europa.eu/en/data/chemical-hazards-data`. **>11,400 toxicity studies**;
  endpoints NOAEL, BMD/BMDL, LD50, ADI, TDI, PNEC with uncertainty factors; pesticide-heavy
  by construction; re-use authorised with attribution but **no formal licence named**.
  **CAS-keyed; structures not confirmed present** — likely needs DSSTox joining, which
  brings its own neutralisation question.

### C6 anaesthetics — nobody has looked, and there is nothing to open

**No machine-readable MAC corpus found.** The literature anchor is Koblin et al. 1994,
"Polyhalogenated and perfluorinated compounds that disobey the Meyer-Overton hypothesis",
`https://pubmed.ncbi.nlm.nih.gov/7978424/` — a table of polyhalogenated and perfluorinated
compounds with anaesthetic potency, **including non-immobilisers that break the
lipophilicity correlation.** FluoBase lists anaesthetics as a compound class, so MAC values
may be reachable through it. **The only community where no corpus exists, rather than one
being blocked.**

### C5 fluoropolymer process chemistry

Nothing new in open form. No telomerisation or fluoromonomer-kinetics corpus surfaced.

---

## The point of the sweep: endpoints this project is not tracking

Ranked by (fluorinated count × reachability × provenance quality).

| # | Endpoint | Corpus | Records | F compounds | Reachable | Use category |
|---|---|---|---|---|---|---|
| 1 | **¹⁹F chemical shift (ppm)** | nmrshiftdb2 ¹⁹F | 5,835 signals / 957 molecules | **954 (100%, 0.402 F/heavy)** | VERIFIED, in hand | None. Analytical confirmation only — **but the only endpoint in existence whose every data point is a fluorine atom's own environment** |
| 2 | **N_F ferroelectric-nematic transition T + full phase sequence** | nfml | 816 | **572 (70.1%)** | VERIFIED, in hand | Display/electro-optic. BOTH routes present |
| 3 | **Electrolyte ionic conductivity vs T and composition (mS/cm)** | CALiSol-23 | 13,825 | 8 of 12 salts; 9,647 rows | VERIFIED, in hand | Battery electrolytes. PFAS-ROUTE (LiPF₆/FEC/TFP) vs PFAS-FREE-ROUTE (LiBOB/LiBMB/LiClO₄) on one endpoint |
| 4 | **Clearing T / nematic–isotropic T (°C)** and **LC melting point** | Liquid-Crystal-Predictor | 671 + 814 | 51 + 238 | VERIFIED, in hand | Display materials. Includes 4 C₆F₁₃/C₈F₁₇ discotic PFAS incumbents |
| 5 | **Deoxyfluorination reaction yield (%)** | doyle-lab-ucla `deoxyF` | 740 | 46 compounds, 6 F-bearing inputs, all products F | VERIFIED, in hand | **Synthetic access to any fluorinated replacement candidate** |
| 6 | **Homolytic + heterolytic BDE, redox potential, Mayr electrophilicity/nucleophilicity — for fluorinated compounds** | FluoBase | 7,373 properties | **2,050 (100%)** | REPORTED, host blocked | **Overlaps this project's BDE and oxidation/reduction-potential work; the fluorine coverage a C/H/O/N BDE database cannot have** |
| 7 | **logBB / BBB permeability** | B3DB | 7,807 + 1,058 | 1,120 + 163 | VERIFIED, in hand | Bioavailability; the comparator any PET-tracer corpus gets scored against |
| 8 | **Radiochemical yield · molar activity · labelling method** | RaDaP | ~1,000 compounds | ~100% by construction | REPORTED, not machine-readable | Synthetic access; decay-corrected/isolated unverifiable until fields are seen |
| 9 | **Foliar DT50 · aerobic soil DT50 · Koc · GUS leaching index** | NPIC HPT | unknown | unknown | REPORTED, JS-gated | Environmental persistence of agrochemical replacements |
| 10 | **NOAEL · BMDL · LD50 · ADI · TDI · PNEC** | OpenFoodTox 3.0 | >11,400 studies | unknown, pesticide-heavy | REPORTED, Zenodo blocked | Regulatory thresholds for candidates |
| 11 | **Minimum alveolar concentration (MAC)** | none found | — | — | UNCERTAIN | Volatile anaesthetics. **No corpus in open machine-readable form** |

**Densest community in fluorine, measured not assumed:**
¹⁹F NMR (100%, **0.402 F per heavy atom**) > ferroelectric nematics (70.1%, 0.122) ≈
Li-electrolyte rows (69.8%) ≫ LC melting-point slice (29.2%) ≈ LC molecules generally
(27.5%) > B3DB (14–15%) > **LC clearing-point slice (7.3%)**.

**Radiotracer chemistry is excluded from that ranking not because it is sparse but because
no radiotracer corpus with machine-readable structures was reachable — the community ranked
first is the one with nothing to count.**

---

## Contradictions of our own brief (Rule 8)

1. **Liquid crystals are not a uniformly fluorine-dense community** — one slice is 7.3%,
   below the logP set used as a middling example.
2. **Fluorine density tracks the populated endpoint column, not only the community:** 29.2%
   vs 7.3% inside a single corpus by the same authors. **This refines the corpus-domain
   thesis rather than refuting it.**
3. CALiSol-23's published conductivity range (0–38.1 mS/cm) **excludes 27 negative rows that
   are in the file.**
4. CALiSol-23's "14 salts" are **12 chemicals** — one whitespace duplicate and one compound
   under two names.
5. nfml's two headline split files are **model predictions on generated molecules**, not
   measurements; 602/676 flagged out-of-distribution **by the authors themselves**.
6. **Our 8.5% logP figure and the dual-SMILES artefact both reproduce exactly** — the prior
   sweeps' arithmetic holds.

---

## New local files

Under `/home/claude/opera/data_x/`: `dl_19f/repo/` (¹⁹F SD file) · `dl_lc/lcp/` and
`dl_lc/nfml/` (liquid crystals) · `dl_calisol/calisol.csv` · `dl_doyle/repo/deoxyF/` ·
`dl_b3db/*.tsv` · counting script `scripts/fcount.py`.
