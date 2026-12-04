# Shortlist — where the DFT features should be tested, and why

A front door for `ENDPOINT_CATALOGUE.md`, which runs to 2,655 lines across
thirteen rounds. This page holds the conclusions. The catalogue holds the
evidence, the counts, and the endpoints that did not survive.

Nothing here is a model. Everything here is a measured property of a dataset
that exists on your machine or can be downloaded.

---

## The reframe that organises all of it

The LD50 attempt failed for a reason worth stating once more, because it
decides which endpoints are worth touching.

It did not fail for lack of compounds. It failed because the expected effect
of the DFT features was 1 to 6% of baseline error, while the irreducible
measurement noise in the labels was 0.243 log units. An effect that small sits
below the detection floor at any sample size you could realistically assemble.
More data would not have rescued it.

So the question for every candidate stopped being *how many compounds* and
became **how much room is there between a good model and the noise floor**.
That is what the three columns below measure.

---

## Tier 1 — four targets, each testing a different model

### 1. Degitz hTTR binding — the cleanest

| | |
|---|---|
| compounds | **75** with an interpolated EC50 |
| label | log10 EC50, 3.16 orders of magnitude, SD 0.802 |
| **noise floor** | **0.041 log units** |
| noise as share of signal | **6.4%** |
| fluorination | 1 to 14 fluorinated carbons |
| incumbent | multilinear regression on **24 compounds** (Weiss et al.) |
| models tested | **logKow, dipole moment**, HOMO–LUMO gap |
| source | `degitz_thyroid.xlsx`, EPA, public domain, already downloaded |

Twelve concentrations per compound over four and a half orders of magnitude,
so you fit your own curves rather than inheriting someone's. The floor is six
times cleaner than your LD50 set and ten times cleaner than ECOTOX. 49 PFAS
bind transthyretin harder than thyroxine itself, so the effect is large.

This is the first endpoint where the **dipole moment** model has a mechanistic
claim rather than a hopeful one: TTR binding is an anionic head group seated
in a binding channel, which is electrostatics plus partitioning.

*Caveat:* single laboratory, so 0.041 is within-lab precision and flatters
transferability. 75 compounds caps K near 20–30.

### 2. AtmVOCkin atmospheric OH rate constants — the only home for BDE

| | |
|---|---|
| compounds | **289** fluorinated, SMILES attached |
| label | log10 k, 9.5 orders of magnitude, SD 1.43 |
| replicates | 552 rows over 289 compounds — a floor is measurable, not yet measured |
| incumbent | structure-activity / group additivity |
| models tested | **BDE** and **HOMO–LUMO gap**, both governing |
| source | DOI `10.25326/36` |

The only endpoint in thirteen rounds where your strongest model — the BDE
model, holdout MAE 1.065 kcal/mol, weakest-bond top-1 accuracy 91.7% — is
mechanistically load-bearing. Hydrogen abstraction rate depends on the C–H
bond strength. That is the BDE model's actual job.

*Outstanding:* measure the noise floor from the 552/289 replicate structure.
Needs `xlrd` installed for the legacy `.xls`.

### 3. The partition family — one mechanism, five datasets, an incumbent that provably fails

| dataset | compounds | note |
|---|---|---|
| **ECOTOX BCF** | **85** | floor **0.390**; near-uniform spread 1–34 F |
| Chen membrane–water / protein–water | 60 | incumbent is linear regression on fluorinated carbon number |
| Albumin binding | 65 | published SVR R² 0.854 |
| Placental / breast-milk transfer | 19–23 | published relationship is **non-monotone** in chain length |
| Brain-to-serum ratio | 5–43 | external validation only |

Models tested: **logKow**, supported by dipole moment.

The argument is the same for all five and it is the strongest in the document.
Bioconcentration is conventionally *predicted from* logKow — that is the
textbook regression. For PFAS it is known to fail, because these compounds
bind serum albumin and fatty-acid-binding proteins rather than dissolving into
lipid. So the incumbent descriptor is simultaneously the obvious one and the
demonstrably wrong one, and the reason it is wrong is physical and stated.

**ECOTOX BCF is the best-conditioned set in the whole catalogue** for spanning
the fluorination range: 79 of 85 are true OECD PFAS, median 11 fluorines, and
the four fluorination bins hold 21 / 20 / 21 / 23 compounds.

*Caveat:* the harmonised BCF range tops out at 10^8.31, which is physically
impossible and marks a surviving unit error. Screen outliers first.

### 4. Pooled acute fish LC50 — the largest well-characterised cell

| | |
|---|---|
| compounds | **165** (164 with structures) |
| records / species / studies | 1,546 / 62 / 206 |
| label | log10 LC50 mg/L, −4.54 to 4.18, SD 1.37 |
| **noise floor** | **0.406** log units |
| headroom above trivial baseline | 63% |
| fluorination | median 3 F; 96 compounds at 1–3 F, 12 at 17+ |
| incumbent | **ECOSAR**, EPA's own regulatory QSAR — a class-based logKow regression |
| source | ECOTOX ASCII, public domain, downloaded |

Beating a regulatory incumbent is worth more than beating an academic one.
And at median 3 fluorines this set is weighted toward the chemistry
replacements are actually made of.

---

## What the four buy you together

They are complementary, not competing. Between them, **five of your seven
models get a test**:

| model | tested where |
|---|---|
| BDE | AtmVOCkin (#2), **F-gas lifetime (#5)** |
| HOMO–LUMO gap | AtmVOCkin (#2), hTTR (#1), **battery window (#6)** |
| dipole moment | hTTR (#1), **F-gas radiative efficiency (#5)** |
| logKow | partition family (#3), fish LC50 (#4) |
| logKaw | — *no endpoint found* |
| oxidation potential | **battery electrochemical window (#6), conditional** |
| reduction potential | **battery electrochemical window (#6), conditional** |

Entries #5 and #6 come from the Round 14 application-sector sweep and are
described below. #6 is conditional on a count that has not been done.

### 5. Fluorinated-gas radiative efficiency and GWP — the best application endpoint

| | |
|---|---|
| compounds | **>200** (Hodnebrog 2013), plus ~500 further absorption spectra and 45 new compounds in the 2020 update |
| labels | radiative efficiency (W m⁻² ppb⁻¹), atmospheric lifetime, GWP at 20 / 100 / 500 yr |
| range | lifetimes from 10.5 days (HFC-1234yf) to 47.1 years (HFC-245cb) |
| chemistry | CFCs, HCFCs, HFCs, PFCs, SF₆, NF₃, hydrofluoroethers — refrigerants, blowing agents, etch gases, heat-transfer fluids |
| models tested | **dipole moment** (IR intensities set radiative efficiency), **BDE** (OH reaction sets lifetime) |
| source | `10.1002/rog.20013`, `10.1029/2019RG000691`; open at PMC7518032 and centaur.reading.ac.uk/31338 |

The only endpoint in the catalogue that is a direct commercial decision
variable. HFO refrigerants displaced HFCs on exactly this number.

*Caveats:* the radiative efficiencies are themselves calculated from spectra
plus a radiative-transfer model, so this is a careful semi-empirical
compilation rather than a clean experimental benchmark. The compounds are
small and volatile — one to four carbons — which is a narrow and unfamiliar
slice next to the C8 surfactants elsewhere here. Your dipole model predicts
the static dipole, while radiative efficiency depends on its *derivatives*
along normal modes, so the claim is one step removed. Tables need extracting
from PDF.

### 6. Battery electrolyte electrochemical window — conditional, and the only redox home

An electrolyte's stability window is bounded by the reduction potential of its
most easily reduced component and the oxidation potential of its most easily
oxidised one. Those are not proxies for your two orphaned models; they are the
same quantities. Fluorination is the design lever, and the literature states
that it works by lowering the HOMO level.

| source | n | kind |
|---|---|---|
| Electrolyte Genome | 4,830 molecules (IP/EA), 4,178 with redox potentials | **computed** |
| MPcules | >170,000 molecules | **computed** |
| **OROP** | **193 molecules**, acetonitrile and DMF | **experimental** |

**The catch is in that last column.** Your redox models were trained to
reproduce your own DFT. Benchmarking them against someone else's DFT at a
different functional and solvation model is a method comparison with a
systematic offset, not validation. The only experimental set is OROP's 193
molecules, compiled for redox-active organics such as quinones, so its
fluorinated subset is probably small.

**The deciding question, and it is one afternoon's work: count OROP's
fluorinated members.** Above 30, the redox models have their first real test.
Below, the honest position is that the extension use — screening far wider
than 4,830 molecules at ML cost — is a platform capability rather than
evidence the features add information, and should be written up that way.

A further complication to carry in: for semifluorinated solvents like
fluoroethylene carbonate, LiF formation on reduction and H-transfer on
oxidation shift the potential by 1.5–2 V and can shrink the window by up to
3.5 V. So the measured window involves a lithium cluster and a reaction
pathway, while an isolated-molecule potential is an upstream quantity.

---

## The two gaps, named plainly

**The redox models have no home with experimental data.** *Revised after Round
14: battery electrolytes (#6) give them a mechanism and a very large body of
computed data, but the experimental benchmark may be too small. The paragraph
below stands for the hazard side.*

Thirteen rounds found exactly one *toxicological* endpoint
where oxidation and reduction potential are mechanistically central:
inhibition of the deiodinases, which is reductive carbon–halogen chemistry at
a selenocysteine site. The Degitz file contains it — and gives 3 to 17
compounds per enzyme, with replicate ranges four to five times worse than
hTTR. Pooling all six iodide-releasing selenoenzymes reaches about 21
compounds. Below threshold.

That is a real finding, not a failure to search. **If those two models are to
be validated, the data has to be generated rather than found.** A 60-compound
extension of the Degitz deiodinase panel would do it, and would be a
genuinely valuable experiment for someone with a plate reader.

**logKaw has no experimental benchmark at all.** The audit established that
Endo 2023 measured logKow for nine compounds and that its K_AW and K_OA values
were *predicted*, not measured. So the logKaw model (Ridge, 2060 features,
reported 0.598) still sits on zero experimental validation points.

---

## Before any test runs

Three things the audit established that must carry into the design:

1. **The `fpc6` control is not optional.** Your DFT features are themselves
   predictions from Morgan fingerprints plus descriptors. A baseline without
   fingerprint information lets a gain be laundered fingerprint signal rather
   than physics. Six PCA components of the same fingerprint, as a standing
   third arm.

2. **Three arms, and the null arm is one-sided.** baseline / baseline+features
   / baseline+**shuffled** features. Adding worthless columns makes a tree
   model slightly *worse* — that is dilution and it is expected. Only a null
   arm that **improves** indicates leakage. `reports/06_mde.txt` has this
   coded as two-sided and is wrong; `07_contrasts.py` supersedes it.

3. **Cluster-level bootstrap, and the cluster counts are optimistic.**
   Sphere-exclusion clustering is non-transitive — median maximum
   cross-cluster Tanimoto came out at 0.475 against a 0.35 cutoff. So cluster
   counts overstate independent units, and every standard error and MDE
   computed from them is too small.

Also: `predict.py` defaults to `model_dir='ML_Models'`, which from the project
root loads the **August** BDE model (holdout MAE 1.357) rather than October's
(1.065). Use `ML_Models/ML_Models/`.

---

## Measured noise floors, all in one place

Every figure below was measured from replicate data, not assumed.

| dataset | MAE floor (log units) |
|---|---|
| Degitz hTTR | **0.041** |
| LD50 (your own set) | 0.243 |
| ECOTOX BCF | 0.390 |
| ECOTOX EC50 | 0.400 |
| ECOTOX pooled fish LC50 | 0.406 |
| ECOTOX interpolated endpoints, all | 0.506 |
| ECOTOX NOEC | 0.790 |
| ECOTOX threshold endpoints, all | 0.798 |

The spread across that table is a factor of twenty, and it is the single most
useful thing this exercise produced. It is also why the NOEC cell with 220
compounds is a worse target than the hTTR cell with 75: a NOEC is the highest
dose at which nobody saw an effect, so it is pinned to the dose ladder the
experimenter chose rather than to the chemical.

---

## Open items

- Measure AtmVOCkin's noise floor from its 552/289 replicate structure (needs
  `xlrd`).
- Screen the BCF outliers above 10^6.
- Convert ECOTOX's µM records to mg/L using the molecular weights now fetched
  — µM was the single commonest unit among interpolated endpoints (3,859
  records against 2,741 for mg/L), so the 442-compound aquatic set will grow.
- Count the fluorinated subset of the NRL foam database's 71 structured
  surfactants. Above 30, reconsider it.
- `invitrodb` HT-H295R steroidogenesis subset — still unextracted.
- ChEMBL fluorinated subset — API confirmed up (ChEMBL_37, 2.92M compounds),
  query not yet written.
- Resolve all 18,598 ECOTOX chemicals to structures to find the trade-named
  trifluoromethyl compounds the name pass cannot see.
