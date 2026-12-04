# FIRST: the file the brief told me to check does not exist

`reports/27_thermoml_compounds.csv` is not on this disk. `/home/claude/opera/data_x/reports/` does not exist; the only `reports/` directory anywhere under `/home/claude` is `/home/claude/henry_raw/henrys-law-constants/reports/`, and it holds no ThermoML output. `find / -name "*thermoml*"` returns only the sweep script `/home/claude/opera/scripts/thermoml_sweep.py` (duplicate at `/home/claude/work/scripts/thermoml_sweep.py`) and two wheels in `/tmp/tml`, `/tmp/tmlx`. **No extracted ThermoML XML archive is on disk either**, so the 8,517/1,120 figures cannot be re-interrogated here and the O₂-in-perfluorocarbon query against ThermoML is unresolved. The script would run against an extracted archive if one is fetched.

**Network is almost entirely closed in this session.** `raw.githubusercontent.com` (200) and `files.pythonhosted.org` (404 at root, reachable) are the only allowed hosts I found. Blocked with exact URLs at the end.

What I *did* find on disk that the brief did not list, and that decides several items: a complete PFAS **membrane-rejection** validation repository, the full **Dawson/Wambaugh half-life** repository including its training table and its two protein-binding predictor files, **Sander Henry's law v5.0.0 as SQLite**, a 289-compound **fluorinated OH-radical kinetics** table, **MoleculeNet**, **ApisTox**, **Biogen ADME**, **SurfPro annotated with nF**, and four **Hansen solubility-parameter** tables.

---

# PART A — USE CATEGORIES

## A1. Medical utensils (SI 165 records)

**Q1.** Two unrelated things under one heading. (a) Solid fluoropolymer devices: PTFE/FEP/PFA tubing and connectors, PTFE-coated guidewires, ePTFE vascular grafts and hernia/pelvic mesh, PTFE-lined catheter hubs, PVDF suture. (b) Perfluorocarbon **liquids**: perfluorodecalin and perfluoro-octyl bromide for liquid ventilation and blood substitution, perfluoro-n-octane and perfluorodecalin as intraoperative retinal tamponade, PFC in organ-perfusion and cell-culture oxygen carriers. (c) A third thing the heading also hides: **fluorinated inhalation anaesthetics** (sevoflurane, desflurane, isoflurane) and **¹⁸F/¹⁹F imaging agents**, which are molecules delivered to patients, not device materials.

**Q2.** (a) Low dynamic friction and chemical inertness; for ePTFE, a controlled node-fibril pore structure that fixes water-entry pressure and tissue ingrowth. (b) Not inertness at all — **oxygen and carbon dioxide solubility**. A perfluorocarbon dissolves roughly 40–50 vol% O₂ against water's ~3 vol%, because the perfluoroalkyl liquid has very weak cohesive interactions (low δ, large free volume) so dissolving a small non-polar gas costs almost no cavitation energy. For retinal tamponade the working property is instead **density** (PFCs are ~1.8–2.0 g/cm³, so they sink and flatten the retina) plus **interfacial tension against saline**. (c) For the anaesthetics the working property is **blood:gas and oil:gas partition coefficient** plus low metabolic lability; fluorine is there to block oxidative metabolism and to raise vapour pressure.

**Q3.** (a) PEEK, polyimide, silicone, polyolefin, parylene-C, hydrophilic polyvinylpyrrolidone coatings, and for grafts polyurethane and decellularised tissue. Real and commercial. (b) **Nothing.** No non-fluorinated liquid is within an order of magnitude on O₂ solubility at body-compatible viscosity and vapour pressure; haemoglobin-based oxygen carriers and silicone oil are not substitutes for the same function (HBOCs are protein, not a liquid phase; silicone oil tamponade is a *lower*-density competitor used differently). For tamponade, silicone oil is a genuine partial replacement — but it works by being *lighter* than water, so it tamponades a different part of the retina. (c) For anaesthetics, xenon and propofol-TIVA exist and are non-fluorinated; they are commercial.

**Q4.** The device replacements are judged on **extractables and leachables measured against the analytical evaluation threshold** under ISO 10993-18/-17, and a fluoropolymer's extractables dossier is near-empty *by the same inertness that makes it work* — an asymmetry that favours the incumbent and that nobody logs as a data point. ISO 10993-1 cannot be the decision-maker: it is a framework with no number in it. The liquids have no replacement route, so there is nothing to score. Silicone oil for tamponade fails where PFC succeeds because its density is below water's.

### Endpoints generated

**E1. O₂ and CO₂ solubility in perfluorocarbon liquids** — Ostwald coefficient (dimensionless, vol gas/vol liquid at 1 atm, 298–310 K), or Bunsen coefficient, or mole fraction at phase equilibrium.
- Route: PFAS-ROUTE only. **Decision-maker** — it is the whole function.
- Property type: **molecular** (a solvation free energy of a small non-polar solute in a fluorinated liquid).
- ML buildable: not from anything on this disk. **Sander Henry's law v5.0.0, opened and counted: 46,434 rows, 10,173 species, 1,076 references, and it is water-as-solvent only.** O₂ has 44 rows, CO₂ 42 rows, all aqueous. **Zero of its 826 notes mention "perfluoro" or "fluorocarbon".** The quantity needed inverts the roles — fluorinated *solvent*, non-fluorinated *solute* — and no on-disk dataset is organised that way.
- Counts: total 0 / fluorinated-as-solvent 0. Not a classification endpoint.
- Provenance (Sander, for the record since it was the obvious candidate): R. Sander compilation **v5.0.0**, rebuilt locally into `/home/claude/henry_raw/henrys-law-constants/out/henry_5.0.0.sqlite`; **provenance is per row** via `htype`, and the legend is explicit — **M (measured) 3,791 · Q (QSPR) 28,735 · V (vapour-pressure/aqueous-solubility derived) 4,888 · X (original paper not available) 2,467 · W (wrong) 72**. Units Hcp in mol m⁻³ Pa⁻¹, with `mindhr_K` temperature dependence. **Live Rule 1 trap, verified: 61.9% of all rows are model output.** Fluorinated species: 486 by formula; but **measured-only is 233 rows, 114 species, 76 references**, against 1,028 QSPR rows on 293 species from 31 references. Taking the 486 headline reads mostly as a QSPR.
- Existing model: none found for gas-in-PFC.
- Verdict: **GENUINE PFAS-SPECIFIC ENDPOINT, NO DATA IN HAND, NO REPLACEMENT ROUTE EXISTS AT ALL.** Highest-value acquisition target in my branch. The place to look is the IUPAC-NIST Solubility Data Series volumes on oxygen and on halogenated solvents, as digitised into ThermoML, where it will be filed as composition at phase equilibrium, not as "solubility" — that hypothesis is untested here because neither the archive nor the sweep output is on disk.
- Confidence: **UNCERTAIN** for whether ThermoML holds it; **VERIFIED** that Sander v5.0.0 does not.

**E2. Liquid density and interfacial tension against saline** for tamponade — g cm⁻³ at 310 K; mN m⁻¹.
- Route: BOTH (silicone oil is the free route). Nice-to-have relative to E1; decision-maker *within* tamponade.
- Property type: molecular.
- Counts: not countable here (ThermoML absent). The brief's already-in-hand figures list surface tension 216 fluorinated and density 588 fluorinated in ThermoML; those are the right columns but I could not open them.
- Verdict: **LIVE, data probably in hand, unverified.** Confidence **REPORTED**.

**E3. Extractables partition coefficient, device polymer → aqueous or isopropanol extraction medium** — log K, dimensionless, per ISO 10993-18 exhaustive/exaggerated extraction at 37–50 °C.
- Route: PFAS-FREE-ROUTE (it is the alternative's gate). **Decision-maker for the device half**, with the incumbent's criterion being Q2's friction/inertness and the alternative's criterion being this. Two endpoints, not one.
- Property type: molecular, and one of the few places a neutral-species partition model applies without the ionisation caveat — extractables from PEEK, silicone, polyolefin and parylene are overwhelmingly neutral oligomers, antioxidants, plasticisers and process aids, not acids.
- ML buildable: in principle; nothing on disk. No extractables dataset present.
- Verdict: **LIVE, DATA-ACQUISITION TARGET.** Confidence **UNCERTAIN**.

**E4. Blood:gas and oil:gas partition coefficient of volatile fluorinated anaesthetics** — dimensionless at 310 K.
- Route: BOTH (xenon, propofol). Nice-to-have.
- Property type: molecular. Note the ionisation caveat does **not** bite here: sevoflurane, desflurane and isoflurane are neutral at all physiological pH, so a neutral-species partition model is structurally matched to them.
- Counts: not on disk. ~10 marketed agents — a handful of compounds, so this is a descriptor-validation set, not a training set.
- Verdict: **LIVE but too small to train on; usable only as an external check.** Confidence **UNCERTAIN**.

---

## A2. Pharmaceutical industry (SI 12 records)

**Q1.** PFAS as *process* materials, not product: PTFE/PFA/ETFE reactor linings, gaskets, diaphragm-pump heads and valve seats; PTFE-faced and PVDF filtration membranes and single-use bioprocess tubing; perfluorinated heat-transfer fluids in lyophilisers and reactor jackets; fluorinated-ether or PFPE vacuum-pump oils; PTFE-coated tablet punches and release agents.

**Q2.** Chemical resistance across pH 0–14 and to chlorinated/fluorinated solvents; wide service temperature; **low surface energy** for release and for non-fouling; for the heat-transfer fluids, a combination of non-flammability, wide liquid range and low viscosity at depressed temperature; for the pump oils, extreme oxidative stability.

**Q3.** PEEK, PPS, PVDF-free polyolefin and polysulfone membranes, glass-lined and Hastelloy/zirconium reactors, EPDM and FFKM-free perfluoroelastomer substitutes (FKM is itself fluorinated — a trap: "fluoroelastomer replacement" usually means a different fluoroelastomer), silicone tubing, mineral and PAO heat-transfer oils, siloxane-based release agents. Suppliers named in practice: Chemours, Solvay/Syensqo, Daikin, 3M discontinuing its PFAS lines.

**Q4.** The replacement is judged on **chemical compatibility rating against the specific process solvent at the specific temperature** — a pass/fail swell-and-extract test, not a continuous property — and on **extractables into the drug product**, i.e. the same AET gate as A1. Silicone fails on solvent swell; PAO oils fail on flammability. The incumbent's criterion (Q2: resistance) and the alternative's criterion (Q4: extractables + swell) are different quantities.

### Endpoints generated

**E5. Equilibrium solvent uptake / swell of an elastomer or liner in a named process solvent** — mass % or volume % at equilibrium, 298–423 K.
- Route: BOTH. **Decision-maker.**
- Property type: **not a property of a single structure** — it is a polymer–solvent pair property. It is predictable from a pair quantity, which is where E6 comes in.
- ML buildable: only as a pair model. No swell dataset on disk.
- Verdict: **LIVE, needs a pair representation, no data in hand.** Confidence **UNCERTAIN**.

**E6. Hansen solubility parameters δD, δP, δH** — MPa^0.5 (stored as Pa^0.5 in the on-disk tables), 298 K; the swell in E5 is predicted from the distance Ra in Hansen space between polymer and solvent.
- Route: BOTH. Decision-maker for E5, nice-to-have on its own.
- Property type: **molecular** (cohesive energy density decomposed into dispersion, polar and H-bonding terms).
- ML buildable: **yes, and data is in hand** — see counts.
- Counts, all VERIFIED by opening and counting: two independent holdings on disk.
  (i) `/home/claude/dl/hsp2/repo/data/HSP_SMILES.csv` — **1,192 compounds with δD/δP/δH and SMILES, 67 fluorinated, 12 PFAS-like (≥2 adjacent CF₂), 55 lightly fluorinated.** Continuous, no label balance.
  (ii) Four tables inside the `chemicals` 1.5.2 package at `/home/claude/hunt/pkgs/chem/chemicals/Misc/` — alshehri 888 rows, ruben_manuel 1,211, hspipy 248, schrier 113. **2,460 rows collapse to 1,294 distinct CAS** (708 CAS in two tables, 118 in three, 74 in all four). Mapped through `/home/claude/hunt/casmap.json`: **1,209 mapped to a structure, 85 unmappable, 76 fluorinated, 14 PFAS-like.** Per table fluorinated: ruben_manuel 66, alshehri 38, hspipy 11, schrier 2.
  Also `data_from_1_filtered.csv` 62 compounds (2 fluorinated, total-δ only) and `data_from_5_filtered.csv` 31 compounds (0 fluorinated).
- Provenance (Rule 1): the `chemicals` tables are **CAS-keyed with no structure column at all — Rule 6 flag** — carry no units in the header (verified to be Pa^0.5 from magnitudes: median δD ≈ 16,800 Pa^0.5 = 16.8 MPa^0.5), no temperature, no measured/estimated flag, and **provenance is dataset-level only, there is no per-row source**. Hansen parameters are themselves usually *fitted* to solvent-sphere data rather than directly measured, so "measured" is the wrong word for most rows and the tables do not say which are which.
- **Live Rule 4 trap, verified:** of 900 CAS present in ≥2 of the four tables, **745 agree to the last digit on δD, 770 on δP, 765 on δH** — the tables are largely copies of one another, so **there is no independent reference count**. Among the ~15–17% that do disagree, the median spread is **0.6 MPa^0.5 on δD and 1.4 MPa^0.5 on δP and δH**, with 90th percentiles of 1.7, 5.0 and 4.2. That inter-source spread is the honest reporting floor, and it is comparable in size to the δP difference between a fluorinated and a hydrocarbon solvent — so a model reporting RMSE below ~0.6 MPa^0.5 on δD or ~1.4 on δP/δH is reporting below the noise of its own labels.
- Existing model: the hsp2 repository ships **XGBoost and a GNN** with notebooks for training, feature generation, SHAP and new-data prediction (`XGBOOST_training.ipynb`, `GNN_training_D/P/H.ipynb`, `SHAP_XGBOOST.ipynb`, `dataset_overlaps.ipynb`), **public code present on disk, 92 MB**, separate model per Hansen component. Split type, metric values and test size in compounds are inside the notebooks and I did not execute them — **REPORTED**, not verified. Descriptors used: the repo computes its own descriptor table (`HSP_descriptors_NO_ERRS_ZEROS.csv`) for the XGBoost arm and uses a graph representation for the GNN arm. The fact that it ships `dataset_overlaps.ipynb` suggests the authors already knew about the copy-overlap problem above.
- Verdict: **LIVE, ML-BUILDABLE, data in hand, fluorinated subset small (67–76 compounds) and the label floor is coarse.** Confidence **VERIFIED** for counts, **REPORTED** for the incumbent's metrics.

---

## A3. Pharmaceuticals (SI 21 records)

**Q1.** Fluorine inside the active molecule. Roughly a quarter of marketed small-molecule drugs carry at least one fluorine; sites are aryl-F, CF₃, CHF₂, OCF₃, SF₅, and ¹⁸F for PET. A few drugs carry a genuine perfluoroalkyl chain (fluorinated steroids are not that; flufenamic/fluorinated quinolones are aryl-F). This is the category where Rule 2's nF>0 headline does the most work — virtually none of it is PFAS-like.

**Q2.** Fluorine is used for: blocking a metabolic soft spot (C–F bond strength, no benzylic oxidation); lowering the pKa of a nearby amine to tune ionisation and permeability; raising lipophilicity locally without adding bulk (F is nearly isosteric with H); dipole-driven conformational locking; and for PET, a 110-minute positron emitter. Pushing past the first answer: the *reason* it blocks metabolism is not only bond strength but that CYP-mediated hydrogen abstraction has nothing to abstract and the C–F σ* is a poor electrophile target — so the real quantity is site-specific metabolic lability, not a bulk descriptor.

**Q3.** Replacement of fluorine inside a drug is not a PFAS-substitution question in the regulatory sense and nobody is doing it; the candidates when it is attempted are chlorine, nitrile, methyl, cyclopropyl, and deuterium at the soft spot. Hypothetical to semi-commercial (deuterated drugs: deutetrabenazine, deucravacitinib are marketed).

**Q4.** The substitute is judged on **the same** endpoints as the incumbent — microsomal intrinsic clearance, hERG, CYP inhibition, permeability — so unusually, Q2 and Q4 are the *same* property here, which is why this category behaves differently from every other in my list. Deuterium often fails because the kinetic isotope effect is masked by a non-rate-limiting step.

### Endpoints generated

**E7. hERG IC₅₀** — µM or pIC₅₀, patch clamp or binding, 298–310 K.
- Route: BOTH (same gate for both). **Decision-maker** — it is the single most common cause of a late-stage kill.
- Property type: molecular.
- ML buildable: yes. **Data not in hand.** ChEMBL target `CHEMBL240` is the right source and the one-query route named in the brief is correct, but **www.ebi.ac.uk is blocked by the proxy in this session**.
- Verdict: **LIVE, BLOCKED.** Confidence **UNCERTAIN** (count unknown).

**E8. CYP3A4 / 2D6 / 2C9 inhibition IC₅₀** — µM.
- Route: BOTH. Decision-maker alongside E7.
- Property type: molecular.
- ChEMBL targets `CHEMBL340`, `CHEMBL289`, `CHEMBL3397`. Blocked. The brief's note that **CYP inhibition is genuinely open — no specified incumbent model** stands; I found none on disk and could reach none.
- Verdict: **LIVE, BLOCKED, and the modelling slot is genuinely unoccupied.** Confidence **UNCERTAIN**.

**E9. Human and rat microsomal intrinsic clearance CL_int** — mL min⁻¹ kg⁻¹ (log-transformed as stored).
- Route: BOTH. Decision-maker for the metabolic-blocking rationale, since it is the direct read-out of Q2.
- Property type: molecular.
- ML buildable: **yes, data in hand.** `/home/claude/x_dl/adme.csv` — the Biogen/Fang single-laboratory ADME set. **VERIFIED: 3,521 compounds, all unique SMILES, 5 collections; 644 fluorinated (18.3%); ZERO PFAS-like.** Fluorinated non-null coverage: **HLM CL_int 566 · RLM CL_int 558 · MDR1-MDCK efflux ratio 491 · solubility pH 6.8 401 · plasma protein binding human 58 · rat 49.** Continuous; no label balance.
- Provenance: single pharmaceutical company, one internal protocol per endpoint, **provenance is dataset-level, not per row**; values pre-log-transformed in the stored columns; no release version in the file. The 58/49 protein-binding counts are a different, much smaller assay campaign inside the same file and should not be pooled with the brief's already-verified "plasma fraction unbound 596 fluorinated" from a separate source without checking overlap.
- Existing model: none bundled on disk.
- Verdict: **LIVE, ML-BUILDABLE, strongest in-hand pharmaceutical asset in my branch.** Confidence **VERIFIED**.

**E10. BACE-1 inhibition pIC₅₀** — a worked single-target potency endpoint.
- Route: BOTH. Nice-to-have (it is one target), but it is the cleanest demonstration that fluorinated pharmaceutical chemistry is half the chemical space.
- Property type: molecular.
- Counts, **VERIFIED and correcting my own first pass** (I initially read the wrong SMILES column and got zero): `/home/claude/toxdl/mdc/latest/bace.csv` — **1,513 compounds, 761 fluorinated (50.3%), 0 PFAS-like.** Label balance all: 691 active / 822 inactive; **fluorinated: 431 active / 330 inactive.**
- Provenance: MoleculeNet `latest` snapshot, assembled from ChEMBL/literature; **per-row provenance absent**; the file carries 596 columns of which most are precomputed 2D descriptors plus a `Model` column marking the authors' own train/valid/test assignment — i.e. **the split is baked into the file**, which is a trap if you re-split it and compare to published numbers.
- Verdict: **LIVE.** Confidence **VERIFIED**.

**E11. Marketed-drug side-effect occurrence (SIDER) and clinical-trial toxicity failure (ClinTox)**.
- Route: BOTH. **Nice-to-have, and arguably not an endpoint at all** — a SIDER label is "this term appears on this drug's label", which is a regulatory-text property of a *product*, conditioned on how much the drug was used and how well it was reported. It is closer to the epidemiological class than to a molecular one.
- Property type: **not a property of a structure.** A label mentioning "hepatobiliary disorders" reflects exposure volume and pharmacovigilance intensity.
- Counts VERIFIED: SIDER `latest` — **1,427 drugs, 164 fluorinated, 2 PFAS-like, 47 CF₃-bearing**, 27 side-effect label columns; among fluorinated, e.g. hepatobiliary 94/70, metabolism-and-nutrition 127/37, product-issues 3/161 — so **label balance ranges from near-even to 2%**, per column. ClinTox — **1,484 drugs, 167 fluorinated, 4 PFAS-like**; among fluorinated **FDA_APPROVED 144/23** and **CT_TOX 141/26**.
- Verdict: **CONFIRM AS A WEAK ENDPOINT, same family of defect as epidemiological endpoints but one step less severe** — it is at least per-molecule. Classify as **not-a-property-of-a-structure**. Confidence **VERIFIED** for counts.

---

## A4. Personal care products and cosmetics (SI 290 records — heaviest in my branch)

**Q1.** PTFE and perfluorinated polymer powders as slip/soft-focus fillers in foundation, pressed powder and mascara; polyperfluoromethylisopropyl ether and perfluoropolymethylisopropyl ether as emollients and water-resistance agents in sunscreen and long-wear foundation; C6 fluorotelomer phosphate esters and perfluoroalkyl silanes for transfer resistance; PTFE in dental floss and shaving foil coatings; fluorinated silicones in hair serum.

**Q2.** Not one property. For the powders, a **coefficient of friction** and a refractive index near 1.35 that scatters softly. For the ether emollients, **simultaneous immiscibility with both water and hydrocarbon oils** — a fluorous third phase — which is what gives transfer resistance; that is the property no hydrocarbon can imitate, and it comes from the very low polarisability and weak dispersion interactions of the perfluoroalkyl chain. For the silanes, low surface energy giving a high water contact angle.

**Q3.** Boron nitride, mica, silica and PMMA microspheres for slip; dimethicone and alkyl silicones, isododecane, polyisobutene and plant-wax esters for water resistance (Dow, Shin-Etsu, Momentive silicone lines; isododecane is universal). Commercial and already dominant in EU reformulation.

**Q4.** The replacement is judged on **skin sensitisation and irritation** and on consumer wear-test performance, not on the physics of Q2. Silicones replicate the low surface energy but **not** the dual immiscibility, so the long-wear claim degrades. This is the category where the regulatory decision-maker and the functional decision-maker diverge most: the function is tribological and interfacial, the gate is toxicological.

### Endpoints generated

**E12. Skin sensitisation potency, EC3** — % w/v inducing a threefold lymph-node proliferation in the murine LLNA; or the OECD 497 defined-approach binary call.
- Route: PFAS-FREE-ROUTE (it is the gate for the alternatives — silicones, PMMA, plant esters). **Decision-maker for this category.** The incumbent's criterion is Q2's dual immiscibility and friction; the alternative's criterion is this. Two endpoints.
- Property type: molecular, in the sense that it is driven by electrophilic protein-haptenation reactivity — a molecular event — though metabolic activation and skin penetration enter.
- ML buildable: **cannot be determined here. The one file that settles it is blocked.** `https://ntp.niehs.nih.gov/iccvam/methods/immunotox/niceatm-llnadatabase-23dec2013.xls` returns **CONNECT tunnel failed, 403 (agent proxy: no rule allows this host)**.
- Counts: unknown. Two figures from the brief that I could not check but that bound it: the **OECD 497 reference set is 196 chemicals, not 1,000–2,000**, and the **LLNA reference-substances list is 22 substances with zero fluorinated**. If the second holds, the regulatory validation set contains no fluorine at all, which is itself the finding.
- Verdict: **LIVE, BLOCKED, and it is the decision-maker for the heaviest use category in my branch.** Highest-priority unblock. Confidence **UNCERTAIN**.

**E13. Human patch-test outcome.**
- Route: PFAS-FREE-ROUTE. Nice-to-have (it corroborates E12).
- **Rule 4 warning carried forward and not resolved here:** the human patch-test database holds **2,277 tests from 1,555 publications** — those are *tests*, not chemicals, and the compound count is far lower. I could not open it. Treat any "2,277-compound" claim as wrong.
- Verdict: **LIVE, UNREACHED.** Confidence **REPORTED**.

**E14. Static and kinetic coefficient of friction of a solid filler against skin or a standard counterface** — dimensionless, ASTM D1894-type.
- Route: BOTH. Nice-to-have relative to E12, but it is the *function*.
- Property type: **not a property of a structure** — it is a property of a particle morphology and a surface pair. PTFE's low friction is a crystalline-lamellae slip phenomenon, not a molecular constant. Boron nitride achieves the same number by a completely different mechanism. A structure-based model cannot represent it.
- Verdict: **CONFIRMED DEAD, PRINCIPLED.**

**E15. Mutual solubility / miscibility gap of a perfluoroalkyl ether against both water and a C12–C16 hydrocarbon** — mole fraction at the miscibility limit, 298–313 K.
- Route: PFAS-ROUTE. **Decision-maker for the function**, nice-to-have for the regulator.
- Property type: molecular, as a pair quantity. Neutral species throughout — the ionisation caveat does **not** apply to polyperfluoromethylisopropyl ether or to isododecane, so a neutral-form partition or activity model is structurally matched here.
- Counts: no data on disk. ThermoML mole-fraction blocks (16,728 blocks, 360 fluorinated compounds per the brief) are the natural home and I could not open them.
- Verdict: **LIVE, data plausibly already in hand, unverified. This is the one place where PFAS-free substitution demonstrably fails on physics and the failure is quantifiable.** Confidence **UNCERTAIN**.

---

## A5. Pesticides (SI 11 records — and the SI count is badly misleading)

**Q1.** Fluorine inside the active ingredient: trifluoromethyl-pyridines and -anilides (fluazinam, flonicamid, fluopyram, fluopicolide), aryl-F herbicides (flufenacet, diflufenican, acifluorfen), fluorinated pyrethroids (cyhalothrin, tefluthrin, bifenthrin), sulfoximines (sulfoxaflor), plus sulfuryl fluoride and cryolite as inorganic fluorine fumigant/insecticide. Also PFAS as *inert* formulation ingredients and as container-fluorination residue (HDPE drums fluorinated for barrier properties leach PFOA) — a separate pathway from the active.

**Q2.** Same molecular logic as pharmaceuticals, redirected: CF₃ and aryl-F block oxidative degradation in plant and insect, extend field persistence, and raise log P for cuticular penetration; the strongly electron-withdrawing CF₃ tunes the binding of the pharmacophore (e.g. succinate-dehydrogenase inhibitors). Pushing past: in pyrethroids the fluorine is at the acid moiety and acts on the *metabolic* half-life in the target insect, which is why fluorination changed the class's field rate from kg/ha to g/ha.

**Q3.** Non-fluorinated actives in the same mode-of-action class, biologicals (Bacillus, RNAi, pheromones), and for the container route simply a different barrier (coextruded EVOH, fluorine-free HDPE with a liner). Commercial.

**Q4.** The substitute is judged on **non-target organism toxicity** — honeybee contact and oral LD50 first, then aquatic — and on environmental persistence. Those are different quantities from Q2's metabolic stability; worse, they are *in tension* with it, because the fluorine that gives field persistence is the same fluorine that gives environmental persistence. The incumbent's criterion is persistence-as-a-virtue; the alternative's is persistence-as-a-liability. One property, two signs.

### Endpoints generated

**E16. Honeybee contact and oral LD50 (binary toxic/non-toxic as distributed)** — µg per bee, 48–96 h.
- Route: BOTH. **Decision-maker** for registration of any agrochemical, fluorinated or not.
- Property type: molecular.
- ML buildable: **yes, data in hand.** `/home/claude/x_dl/apistox.csv`, **VERIFIED by opening and counting: 1,035 compounds total, label balance 296 toxic / 739 non-toxic** — exactly matching the brief. **Fluorinated: 184 (17.8%), of which 6 PFAS-like and 105 CF₃-bearing; label balance among fluorinated 38 toxic / 146 non-toxic (20.7% toxic, below the 28.6% base rate).** Class split among the fluorinated: herbicide 84, insecticide 40, fungicide 35, other agrochemical 16 (non-exclusive). Assay type among fluorinated: **contact 122, oral 52, other 10** — i.e. the single `label` column pools three exposure routes.
- Provenance (Rule 1): compiled from **PPDB and ECOTOX**, per-row `source` column present; among the 184 fluorinated rows, **PPDB 95 and ECOTOX 89** — **both are secondary compilations, so, exactly as the Caco-2 case in the brief, there is no usable independent reference count.** Measured, not predicted. `year` column per row spans **1874 to 2023** among the fluorinated rows alone, so the labels are a 150-year pool of changing protocols. The published binary label was derived from continuous LD50 against a threshold, and the continuous value is not in the distributed file.
- Existing model (Rule 7): **ApisTox benchmark — 1,035 compounds, 296/739, two adversarial splits (maximum-diversity and time-based), best MCC 0.49, public code; GNNs and every pretrained molecular model lose to plain molecular fingerprints.** That last fact is the most informative thing about the endpoint: the signal is substructural alert-like, not conformational. Test size in compounds follows from the split fractions, which I did not open. Descriptors used by the winning baseline: ECFP-type fingerprints.
- Verdict: **LIVE, ML-BUILDABLE, with a strong published incumbent and an unusually high fluorinated share (17.8%).** The SI's 11 records for "Pesticides" understates the real fluorinated-agrochemical space by more than an order of magnitude — **Rule 2 vindicated here more than anywhere.** Confidence **VERIFIED**.

**E17. Field dissipation half-life DT50 in soil** — days.
- Route: BOTH. Decision-maker for persistence.
- Property type: **needs-a-descriptor-we-lack** — DT50 is set by microbial community competence against the specific bond being attacked, and the relevant molecular quantity is a **site-specific enzymatic attack susceptibility at the labile position**, not a whole-molecule number. No general descriptor for that is named in anything I found.
- Counts: not on disk (PPDB holds it but only the bee subset was extracted here).
- Verdict: **LIVE but descriptor-limited.** Confidence **UNCERTAIN**.

---

## A6. Food production industry (SI 7 records)

**Q1.** PTFE and PFA conveyor belts, baking-tray coatings, griddle release surfaces and gasketry; PTFE-lined hoses and dairy/brewery seals; fluorotelomer-treated greaseproof paper and moulded-fibre food contact (bowls, wrappers, microwave popcorn bags); PVDF filtration membranes in beverage clarification; fluoropolymer non-stick in commercial bakery.

**Q2.** For the hardware, low surface energy for release plus a service temperature above 250 °C that silicone cannot hold indefinitely. For the paper, **simultaneous oil and water repellency at very low add-on** — the quantity is the critical surface tension of wetting, which a C6 fluorotelomer pushes below the surface tension of hot grease (~30 mN/m) while a hydrocarbon wax cannot.

**Q3.** Silicone-coated and clay-coated paper, PLA and PBS-laminated fibre, cellulose nanofibril and chitosan barriers, alkyl ketene dimer sizing, and for the hardware ceramic sol-gel coatings and silicone baking mats (Sasa, Solenis, Kotkamills, Footprint and Zume in moulded fibre). Commercial and already in US and EU fast-food supply.

**Q4.** The replacements are judged on **grease resistance (Kit test rating, or TAPPI T559 / oil-kit number) and water vapour transmission rate** and on **migration into food simulant against a specific migration limit** — none of which are the surface-tension quantity of Q2. The fibre replacements usually pass the water test and fail or marginally pass the hot-grease test, because a thick hydrophilic barrier works by tortuosity while the fluorotelomer works by lowering surface energy. **Different mechanisms, hence different endpoints — two, not one.**

### Endpoints generated

**E18. Critical surface tension of wetting of a treated surface** — mN m⁻¹ at 298 K, and the related **air–water surface tension at the CMC of the treating surfactant** — mN m⁻¹.
- Route: PFAS-ROUTE for the mechanism; BOTH if you accept tortuosity as a substitute mechanism. **Decision-maker for the paper function.**
- Property type: molecular for the surfactant; **not a property of a structure** for the coated surface.
- ML buildable: marginally, and **the data on disk is thin.** `/home/claude/surfpro_annotated.csv`, **VERIFIED: 1,503 unique surfactants, 51 fluorinated**, perfluoroalkyl chain length distribution **C4 8 · C5 4 · C6 22 · C7 3 · C8 9 · C10 1** plus 4 with nF but no perfluoroalkyl chain. Endpoint coverage among the 51 fluorinated: **CMC 50 · air–water surface tension at CMC 18 · Γ_max 18 · A_min 18 · Π_CMC 6 · pC20 6.** Surfactant type among fluorinated: non-ionic 21, anionic 18, cationic 4, gemini cationic 4, mixture 4.
- Provenance: SurfPro, per-row `Ref_*` and `SubRef_*` columns per endpoint; among the fluorinated rows there are **9 distinct CMC references and 6 distinct sub-references** — so 50 CMC values rest on **9 references**. Measured. Temperature per row, 20–27 °C across the fluorinated rows. **Rule 6: 4 of the 51 are flagged `mixture`.**
- **Rule 4:** 51 compounds and 9 references is not a modelling set for the fluorinated arm; it is a validation set.
- Existing model: SurfPro ships train/test/literature/imputed splits; `surfpro_imputed.csv` is a **model-filled** version and must not be pooled with the measured file — a live trap on this disk.
- Verdict: **LIVE but the fluorinated arm is too small to train on; 18 surface-tension values is the binding constraint, not the 1,503 headline.** Confidence **VERIFIED**.

**E19. Specific migration of a coating component into a food simulant** — mg kg⁻¹ food, EU 10/2011 conditions.
- Route: PFAS-FREE-ROUTE (the gate for fibre and silicone alternatives). **Decision-maker for the regulator.** Same structural family as E3 and the pharmaceutical-industry extractables endpoint — three use categories converge on one quantity.
- Property type: molecular partition, and the migrants are neutral (oligomers, waxes, sizing agents), so a neutral-species partition model is structurally matched.
- Counts: no data on disk.
- Verdict: **LIVE, DATA-ACQUISITION TARGET, and it is the single most reused endpoint across my branch.** Confidence **UNCERTAIN**.

---

## A7. Sealants and adhesives (SI 46 records)

**Q1.** Fluoropolymer and fluoroelastomer sealants: PTFE thread-sealant tape and anaerobic thread lockers, FKM/FFKM and fluorosilicone O-rings and form-in-place gaskets, PFPE-thickened greases, perfluoropolyether-based structural adhesives in aerospace, fluorinated acrylate pressure-sensitive adhesives, fluorosurfactants as **wetting and levelling additives at 0.01–0.5%** in waterborne adhesives and coatings.

**Q2.** Two properties, usually conflated. For the bulk elastomer: resistance to fuel, hydraulic fluid and amine, plus a glass transition low enough to seal cold and a service ceiling above 200 °C. For the surfactant additive: **the ability to lower the surface tension of a waterborne formulation below ~22 mN/m**, which hydrocarbon and silicone surfactants cannot reach — that is a dynamic surface tension at a short adsorption timescale, not an equilibrium one, because it has to work during coating flow.

**Q3.** Silicone and polyurethane sealants, acrylic PSAs, EPDM and HNBR for the elastomer; siloxane and gemini hydrocarbon surfactants and polyether-modified siloxanes (BYK, Evonik Tego, Dow) for the additive — plus the "replacement" that is really a substitution within the class: C6 fluorotelomer for C8.

**Q4.** The elastomer replacements are judged on **volume swell in the service fluid at temperature** and on **compression set** — not on Q2's generic "resistance". The surfactant replacements are judged on **dynamic surface tension at 10–100 ms** and fail there even when their equilibrium surface tension is adequate, because siloxanes diffuse to a fresh interface more slowly per unit surface-tension reduction. **That dynamic-versus-equilibrium split is the endpoint the previous sweep would have collapsed into one.**

### Endpoints generated

**E20. Hansen solubility parameters and the derived Hansen distance Ra to a service fluid** — see E6, same data, same counts (1,192 compounds / 67 fluorinated with structures; 1,294 CAS / 76 fluorinated via the `chemicals` tables). **Decision-maker** for the elastomer half. Route BOTH. Confidence **VERIFIED**.

**E21. Equilibrium air–water surface tension at the CMC, and CMC itself** — mN m⁻¹ and mol L⁻¹.
- Route: BOTH. Nice-to-have (equilibrium is not the gate).
- Property type: molecular.
- Counts: as E18 — **51 fluorinated surfactants, 50 with CMC, only 18 with surface tension at CMC, 9 references.** VERIFIED.

**E22. Dynamic surface tension at a fixed adsorption age (10 ms, 100 ms, 1 s)** — mN m⁻¹, maximum-bubble-pressure method.
- Route: BOTH. **Decision-maker for the additive half** — this is where the PFAS-free route actually fails, and the equilibrium number does not show it.
- Property type: molecular, but it is a **kinetic** quantity (adsorption rate to a fresh interface), governed by monomer diffusivity and an adsorption barrier, not by an equilibrium energy. **Needs-a-descriptor-we-lack: a monomer diffusion coefficient and an adsorption-barrier height, neither of which is a standard computed descriptor.**
- Counts: **zero.** SurfPro carries equilibrium quantities only — no dynamic-surface-tension column exists in it (verified: its 25 columns are CMC, pCMC, AW_ST_CMC, Γ_max, A_min, Π_CMC, pC20, C20, temperature, references, structure fields, nF, pf_chain). No dynamic data anywhere on disk.
- Verdict: **LIVE, GENUINELY NEW ENDPOINT THE PREVIOUS SWEEP DID NOT HAVE, NO DATA AT ALL, AND DESCRIPTOR-LIMITED.** Confidence **VERIFIED** that the data is absent.

---

## A8. Biotechnology (SI 16 records)

**Q1.** Three distinct things. (a) PTFE/PFA/PVDF single-use bioprocess tubing, sterile-filter membranes, vent filters and chromatography hardware — same material story as A2. (b) Perfluorocarbon emulsions as **oxygen carriers in cell and tissue culture and in bioreactors**, and PFC as a second phase in two-phase fermentation. (c) **Fluorous-phase chemistry and ¹⁹F reporters**: fluorous solid-phase extraction tags, ¹⁹F NMR labels for protein dynamics, fluorinated amino acids for protein engineering, and perfluorinated membranes in bioelectrochemical systems.

**Q2.** (a) Inertness and extractables-poverty. (b) **Oxygen solubility again** — the same property as the medical-utensil liquids, in a different market. (c) For the fluorous tags, the **fluorophilicity** — partition coefficient between a perfluorinated solvent and an organic solvent, which is an orthogonal-phase property with no hydrocarbon analogue; for ¹⁹F NMR, a 100%-abundant spin-½ nucleus with zero biological background and a chemical-shift range ~20× wider than ¹H.

**Q3.** (a) PEEK, silicone, polyethersulfone, polycarbonate — commercial. (b) **Nothing**, as in A1. (c) **Nothing for ¹⁹F** — there is no other nucleus with 100% abundance, spin ½, high gamma and zero biological background. Deuterium and ¹³C labelling exist but require isotope enrichment and have background or sensitivity problems. For fluorous tags, ionic-liquid and silica-fluorous hybrids are hypothetical.

**Q4.** No replacement route to score for (b) or (c). (a) is the AET extractables gate once more.

### Endpoints generated

**E23. O₂ solubility in perfluorocarbon** — identical to E1. Route PFAS-ROUTE, **decision-maker**, molecular, no data, **no replacement route exists at all**. This is the second of three use categories in my branch that converge on E1, which raises its priority above everything else here.

**E24. Fluorophilicity: partition coefficient between a perfluorinated solvent and an organic or aqueous phase** — log P(FC-72 or perfluoromethylcyclohexane / toluene or water), dimensionless, 298 K.
- Route: PFAS-ROUTE. Decision-maker for fluorous-phase methods.
- Property type: **molecular**, and this is a partition coefficient on **neutral species by construction** — fluorous tags are neutral — so a neutral-form partition model is structurally matched here without caveat. It is, however, a *different solvent pair* from octanol/water, so an octanol/water-trained model is out of domain on the solvent axis, not the solute axis.
- Counts: no data on disk. ThermoML distribution-coefficient blocks would be the place; unverified.
- Verdict: **LIVE, NO DATA IN HAND, NO REPLACEMENT ROUTE.** Confidence **UNCERTAIN**.

**E25. ¹⁹F chemical shift and ¹⁹F chemical-shift anisotropy / relaxation** — ppm relative to CFCl₃; T₁/T₂ in s.
- Route: PFAS-ROUTE. **Decision-maker** for the ¹⁹F-reporter function, and **no replacement route exists at all.**
- Property type: molecular, and specifically an electronic-structure property (nuclear magnetic shielding tensor).
- Counts: no ¹⁹F shift dataset on disk.
- Verdict: **LIVE, NEW ENDPOINT, NO DATA IN HAND.** Confidence **VERIFIED** that nothing on this disk holds it.

---

## A9. Water and effluent treatment (SI 4 records — and the brief is right that this is where PFAS *matter*)

**Q1.** Here PFAS are the **target**, not the material. The functions are (a) **separation** — granular activated carbon, ion-exchange resin, nanofiltration and reverse osmosis, foam fractionation; and (b) **destruction** — electrochemical oxidation, UV/sulfite reductive defluorination, plasma, supercritical water oxidation, hydrothermal alkaline treatment, ball-milling. A minor third: PVDF and PTFE as the *membrane material* doing the separating, which is a use-function the category also contains.

**Q2.** For GAC and resin: hydrophobic and electrostatic partitioning onto the sorbent. For NF/RO: **size exclusion plus Donnan exclusion** — the molecule is rejected because its hydrated volume exceeds the pore and because the membrane surface and the perfluoroalkyl anion carry the same sign. For foam fractionation: surface activity, i.e. the air–water adsorption that E18/E21 measure. For destruction: the C–F bond must be broken, and the rate-limiting molecular event is either direct electron transfer to the head group (reductive) or hydroxyl/sulfate-radical attack and subsequent Kolbe-type decarboxylation (oxidative) — in both cases the first step is at the **functional head group, not the perfluoroalkyl chain**, which is why chain length shifts kinetics only weakly and head-group identity shifts them strongly.

**Q3.** Not a substitution question. The competing routes replace each other: resin vs GAC vs membrane vs foam; and destruction replaces disposal.

**Q4.** As the brief says: **the endpoints here are destruction and separation performance, not use-function performance.** And the decisive finding is what the performance is a property *of*.

### Endpoints generated

**E26. PFAS rejection by nanofiltration or reverse osmosis** — fractional rejection, dimensionless 0–1.
- Route: this is the treatment route, not a substitution route; tag **PFAS-ROUTE (target-side)**. **Decision-maker** for membrane treatment design.
- Property type: **predominantly NOT a property of a structure, and I can now put a number on it.**
- Counts and provenance, all **VERIFIED by opening `/home/claude/memb/PFAS-membrane-rejection-validation/`**: source is the unchanged Supporting Information of **Tomsovic, Gu, Doudrick & Straub, Environ. Sci. Technol. 2026, 60, 13711–13723, doi 10.1021/acs.est.6c02287, CC BY 4.0**, SHA-256 `ecd4349b...8095a3a`, redistributed with a reproducibility manifest. Primary analysis set **P2424: 2,424 rows · 37 PFAS · 112 membranes · 61 studies · 61 distinct DOIs · publication years 2006–2025**. **307 rows (12.67%) are right-censored at the analytical LOQ and 2,117 are exact — and the censoring is recorded in a separate `LOQ_flag` column, exactly the pattern the brief warns about.** The response is additionally **truncated below** by the eligibility rule (rejection ≥ 0.50), so it is censored above and truncated below inside a narrow band: mean 0.913, SD 0.100, median 0.951, max 0.9999. Class split NF 2,206 / RO 218. Feed: lab 1,194 / pure water 855 / raw 359. Measured, per-row DOI, per-row study and membrane identifiers, stable row UIDs.
- **Rule 4, the decisive number: 2,424 "data points" are 37 compounds.** Top of the distribution: PFOS 565, PFOA 346, PFHxA 281, PFHxS 175, PFBA 163, PFBS 144, PFPeA 103, PFHpA 80, PFNA 63, PFDA 46, PFHpS 43, 6:2 FTSA 40. The three most-studied compounds are 49% of all rows.
- **Variance decomposition I computed on log-free rejection (between-group variance share of total): PFAS identity 0.120 · membrane identity 0.424 · study identity 0.348 · membrane class 0.050 · feed type 0.001.** The molecule accounts for **12%**. The membrane and the laboratory account for 77%.
- Existing model (Rule 7), and this is the sharpest result I have: the published incumbent is a **13-feature censor-aware accelerated-failure-time model**. **Descriptors it uses — recorded as required: only three of the thirteen are molecular — `volume_Å3`, `dipole_debye`, `pKa`.** The other ten are `pwp_LMH/bar` (pure-water permeance), `ON` (membrane charge descriptor), `pH`, `temp_ºC`, `flux_LMH`, `pfas_feed_conc_µg/L`, `mon_cat_mM`, `di_cat_mM`, `tri_cat_mM`, `doc_mg/L`. Mean |SHAP| across five folds: molecular **volume 0.30–0.42** (second-largest of all thirteen), **dipole moment 0.012–0.067**, **pKa 0.007–0.027**. So the incumbent carries a dipole moment and a pKa and they contribute near-zero; the molecular work is done by volume alone.
  **Split type decides everything here.** From `04_Tables/split_strategy_summary.csv`: row-random R² **0.302**, cluster-stratified **0.296**, PFAS-blocked **0.203**, membrane-blocked **0.082**, **study-blocked R² −0.038**. From `reviewer_m3_study_blocked_baselines.csv`, study-blocked, n=2,424 / n_exact=2,117: 13-feature AFT **R² −0.0175, RMSE 0.1037, MAE 0.0692, c-index 0.597**; **training-set exact-row mean R² −0.0232** — i.e. **the full model does not beat the mean out-of-study**. Two-feature AFT (PFAS volume + water permeance) **R² −0.208**. **"Empirical AFT (logP + PFAS volume)" R² −0.338, c-index 0.490** — recorded because it is the published incumbent's own logP-containing baseline and its measured out-of-study value. Bound violation (predictions outside [0,1]) 0.76–0.99 under study-blocking. Fold-mean R² −0.181 with fold SD 0.421 — the fold-to-fold scatter is larger than any effect. **Public code: yes, full repository with `run_all.py`, a 24-package lock file, SHA-256 manifest and a verified clean re-run (11 steps, ~17 min, 123 tables regenerated).** Test size: study-blocked holdout of 13 studies in the Fig. 3 analysis; `Table_R3_04_fixed_split_membership.csv` has the membership.
- Verdict: **LIVE as a dataset, but the endpoint is NOT A PROPERTY OF A STRUCTURE in its dominant term.** The molecular share is 12% and the published model's out-of-study R² is negative. A structure-only model of PFAS rejection cannot work and the data proves it. Confidence **VERIFIED**.

**E27. Defluorination extent and rate under a named destruction technology** — % fluorine released as F⁻ at a stated energy dose, and a pseudo-first-order rate constant k (min⁻¹ or L kWh⁻¹).
- Route: PFAS-ROUTE (target-side). **Decision-maker** for destruction.
- Property type: **molecular at the head group.** The initiating event is electron transfer to, or radical attack at, the carboxylate/sulfonate head — so the molecular quantity is a head-group redox susceptibility, and that is one place where chain length genuinely is not the variable.
- ML buildable: **no data in hand.** `/home/claude/dl_gac`, `/home/claude/dl_fate` and `/home/claude/dl_dryad` are all **empty directories** — three download attempts that produced nothing. Nothing else on disk holds defluorination data.
- Counts: 0 / 0.
- Verdict: **LIVE, HIGHEST-ATTENTION REGULATORY AREA, ZERO DATA IN HAND.** Confidence **VERIFIED** that it is absent here.

**E28. Air–water adsorption for foam fractionation** — Γ_max (mol m⁻²) and A_min (Å² molecule⁻¹).
- Route: PFAS-ROUTE (target-side). Nice-to-have.
- Property type: molecular.
- Counts: SurfPro's fluorinated arm — **18 compounds with Γ_max and 18 with A_min**, VERIFIED. Far too few, and they are *surfactant products*, not the PFAA contaminants of interest.
- Verdict: **LIVE but data-starved.** Confidence **VERIFIED**.

**E29. Atmospheric OH-radical rate constant** — k_OH, cm³ molecule⁻¹ s⁻¹, with Arrhenius A, E/R and T range.
- Route: target-side; relevant to air stripping and to A10. Nice-to-have for water treatment, **decision-maker for A10**.
- Property type: molecular (a transition-state barrier).
- ML buildable: **yes, data in hand.** `/home/claude/atmvockin_F_OH.csv`, **VERIFIED: 289 fluorinated compounds, all 289 parse, 0 unparseable, 100 PFAS-like (≥2 adjacent CF₂), nF 1–19, all 289 carry k, 167 carry a full Arrhenius A/B/n with Tlow/Thigh.** k spans **1.0×10⁻²⁰ to 3.5×10⁻¹¹** — nine orders of magnitude, and **the 1×10⁻²⁰ values are upper-limit placeholders for fully fluorinated species that do not react with OH at all, so the low end is left-censored and must not be fitted as a point value.** Continuous; not a classification endpoint.
- Provenance: an atmospheric VOC kinetics compilation, columns `No., Smiles, nF, kv, A, B, n.1, Tlow, Thigh`. **Measured/evaluated recommendations. Provenance is dataset-level — there is no per-row reference and no per-row measured/estimated flag**, which is a real limitation: evaluated kinetic compilations mix direct measurements with relative-rate determinations and with recommendations. Units not stated in the header.
- Verdict: **LIVE, ML-BUILDABLE, 289 fluorinated compounds with 100 PFAS-like is one of the better fluorine-rich physical datasets on this disk and it was not in the brief's already-in-hand list.** Confidence **VERIFIED**.

---

## A10. Tracing and tagging (SI 27 records)

**Q1.** Perfluorocarbon tracers released at known rates and detected at ppq–ppt: perfluoromethylcyclohexane, perfluorodimethylcyclohexane, perfluorotrimethylcyclohexane, perfluorodecalin, plus SF₆ and the SF₅CF₃ family. Used for atmospheric and building ventilation tracing, reservoir inter-well tracing, pipeline leak location, and for tagging explosives and ordnance. Also ¹⁹F-tagged markers in forensic and product-authentication use, and PFC-filled microbubbles as ultrasound contrast tracers.

**Q2.** Not one property but a conjunction of four, and this is a category where the previous sweep would certainly have taken only the first. (i) **Zero natural background** — the compound does not exist in nature, so the detection floor is instrumental rather than ambient. (ii) **Extreme inertness**, i.e. an OH rate constant so small the atmospheric lifetime is centuries to millennia, which is what guarantees the tracer is conserved. (iii) **Very high electron-capture detector response**, because the perfluoroalkyl group has a large electron affinity — this is what gives the ppq detection limit and it is an electronic property. (iv) A vapour pressure in the right window to be releasable and samplable.

**Q3.** Isotopically labelled gases (SF₆ is itself fluorinated; ²H/¹⁸O water, ³He, Kr/Xe isotopes), deuterated hydrocarbons, DNA-barcoded and fluorescent-particle tracers, and for reservoir work fluorinated benzoic acids (still fluorinated). For (iii) **nothing non-fluorinated comes close** — no hydrocarbon has the electron affinity to give an ECD response at ppq.

**Q4.** The non-fluorinated alternatives fail on different axes: isotope tracers have a natural background, so their detection limit is set by ambient variability and not by the instrument; particle tracers are not conserved. The replacements are judged on **detection limit against ambient background** — a different quantity from Q2(ii)'s lifetime. And the modern decision-maker is now a third thing again: **global warming potential**, because these tracers are among the most potent greenhouse gases known and ventilation tracing is being restricted on that basis.

### Endpoints generated

**E30. Atmospheric lifetime via k_OH** — years, from E29's k.
- Route: PFAS-ROUTE. **Decision-maker for tracer conservation.**
- Property type: molecular.
- Counts: as E29 — **289 fluorinated compounds, 100 PFAS-like, 167 with Arrhenius**, with the caveat that the species of tracer interest sit at the **left-censored 1×10⁻²⁰ floor**, i.e. the very compounds this category cares about are exactly the ones whose values are non-detects. **That is the central data problem for this item and it is a censoring problem, not a scarcity problem.**
- Verdict: **LIVE, data in hand, but censored precisely at the compounds of interest.** Confidence **VERIFIED**.

**E31. Electron-capture detector response factor / molecular electron affinity** — relative response factor (dimensionless) or EA in eV.
- Route: PFAS-ROUTE. **Decision-maker for the detection function, and no non-fluorinated replacement route exists at all.**
- Property type: molecular, electronic.
- Counts: **zero on disk.** No ECD response dataset and no electron-affinity dataset among the OPERA files, the `chemicals` package tables or anything else I opened.
- Verdict: **LIVE, GENUINELY NEW ENDPOINT, NO DATA IN HAND, NO REPLACEMENT ROUTE.** Confidence **VERIFIED** absent.

**E32. Radiative efficiency and 100-year global warming potential** — W m⁻² ppb⁻¹ and dimensionless CO₂-equivalent.
- Route: BOTH (it is the gate on the incumbent *and* the alternative). **Decision-maker in current regulation**, and the newest of the three.
- Property type: molecular — radiative efficiency is an integral over the IR absorption cross-section, which is a vibrational-spectrum property; GWP additionally requires the lifetime from E30, so **GWP is a composite of two endpoints and should not be modelled as one.**
- Counts: no IR cross-section or radiative-efficiency dataset on disk.
- Verdict: **LIVE, NO DATA IN HAND; and note that splitting GWP into radiative efficiency × lifetime is the correct decomposition and the previous sweep would have treated GWP as a single endpoint.** Confidence **VERIFIED** absent.

---

## A11. Ammunition (named in Glüge with no SI sheet)

**Q1.** Thin and genuinely uncertain, and the honest answer is that the category is poorly characterised in the open literature. What is documented: PTFE in the jacket of certain armour-piercing and "metal-matrix" projectiles (the PTFE/bronze KTW and "Teflon-coated bullet" lineage); PTFE and fluoropolymer dry-film lubricants on cartridge cases, bolts and barrels; **PTFE as an oxidiser in magnesium/Teflon/Viton (MTV) decoy flares and in some incendiary and thermobaric fills**; **Viton (FKM) as a binder in MTV and in pyrotechnic compositions**; fluoropolymer sealants and primer waterproofing; and PFAS in the firing-range environment as a legacy of AFFF rather than of the ammunition.

**Q2.** Three different things again. For the jacket and the lubricant: low friction, barrel-wear reduction. For MTV: PTFE is not a lubricant there at all — it is a **fluorine donor**, and the reaction Mg + (C₂F₄)ₙ → MgF₂ + C is exploited because **MgF₂ has an exceptionally large negative enthalpy of formation** and the reaction radiates strongly in the 3–5 µm band that IR seekers watch. The working property is an **enthalpy of reaction and a spectral emissivity**, not a surface property. For the Viton binder: it holds the composition together while itself being a fluorine donor, so binder and oxidiser chemistry are the same chemistry.

**Q3.** For the jacket and lubricant: molybdenum disulfide, tungsten disulfide, nickel and DLC coatings, polymer-coated and copper-plated projectiles — commercial. For MTV: there is work on non-fluorinated IR-decoy formulations (metal/metal-oxide thermites, boron-based and "spectrally balanced" compositions), but **nothing non-fluorinated matches MTV's combination of 3–5 µm radiance, ignition reliability and storage life**, so this is effectively a no-replacement case. For the binder: hydrocarbon and silicone binders exist but give up the fluorine-donor contribution to output.

**Q4.** The alternatives for the jacket are judged on wear and on legality (the PTFE-jacketed armour-piercing lineage is restricted in the US on entirely different grounds), not on friction alone. The MTV alternatives are judged on **spectral radiant intensity in the 3–5 µm band per unit mass** and on ignition/burn-rate reproducibility, which are different quantities from the enthalpy of Q2 — the enthalpy sets the ceiling, the emissivity and burn rate set what you get.

### Endpoints generated

**E33. Enthalpy of reaction of a fluorine-donor polymer with a metal fuel** — kJ mol⁻¹ or kJ g⁻¹ of mixture, and the related **standard enthalpy of formation** of the fluoropolymer and of the metal fluoride product.
- Route: PFAS-ROUTE. **Decision-maker for the ceiling on performance.**
- Property type: **molecular for the fluoropolymer repeat unit and the product fluoride; not a property of a structure for the mixture** — the mixture value depends on stoichiometry, particle size and packing.
- ML buildable: partially. The `chemicals` package sweep on disk shows **`Reactions/Yaws Hf S0 (g).tsv` — 5,030 rows, 4,057 with structures, 261 fluorinated, 973 unmatched** (from `/home/claude/hunt/sweep.json`, a prior sweep's output, so **REPORTED** not re-verified by me). That is gas-phase formation enthalpy for small molecules, not for polymer repeat units or for condensed-phase metal fluorides, so it does not cover the quantity.
- Verdict: **LIVE, partially covered, but the covered part is the wrong phase.** Confidence **REPORTED**.

**E34. Spectral radiant intensity in the 3–5 µm band per unit mass, and linear burn rate** — W sr⁻¹ g⁻¹; mm s⁻¹.
- Route: BOTH. **Decision-maker for the decoy function.**
- Property type: **not a property of a structure.** It is a property of a formulation, a particle-size distribution and a geometry. A structure-based model has nothing to predict.
- Verdict: **CONFIRMED DEAD, PRINCIPLED.** Confidence **VERIFIED** by reasoning, no data needed.

**E35. Coefficient of friction and wear rate of a projectile or bore coating** — dimensionless; mm³ N⁻¹ m⁻¹.
- Route: BOTH. Decision-maker for the lubricant function.
- Property type: **not a property of a structure**, same reasoning as E14.
- Verdict: **CONFIRMED DEAD, PRINCIPLED.**

**Overall for Ammunition: no SI sheet, no data on disk, and of the three endpoints the chain generates, two are principled deaths and the third is in the wrong phase. This is the weakest item in my branch and I recommend it be closed rather than pursued** — with the one exception that the MTV case is a clean, citable example of "no replacement route exists at all."

---

# PART B — TOXICOLOGY ENDPOINTS RE-DERIVED

## B1. Serum elimination half-life — **DEATH OVERTURNED: DATA-ONLY, with a named mechanism**

**Q1.** The time for serum concentration to fall by half after exposure stops. It is measured because it converts an external dose into an internal one, and because for PFAS it is the single most consequential number — a human PFOS half-life of years rather than hours is why body burdens accumulate at all.

**Q2.** The molecular event is **not** metabolism — perfluoroalkyl acids are not metabolised. The acid is filtered at the glomerulus and then **actively reabsorbed from the proximal tubule lumen back into blood by organic anion transporters** (OAT1/OAT3 on the basolateral side, OAT4/URAT1 and OATP1A2 apically; NTCP and OATP1B1/1B3 in liver), while simultaneously being held in the central compartment by **albumin and fatty-acid-binding-protein binding**, which keeps it from being filtered in the first place. So there are two molecular quantities: **transporter affinity** and **plasma/tissue protein binding affinity**. Push past the first answer: it is specifically *saturable, species-divergent* transporter affinity, which is why the rat–human difference is three orders of magnitude for the same molecule.

**Q3.** Not a substitution question — it is a hazard endpoint. The "replacement" framing applies only indirectly: a short-chain or ether-linked replacement (GenX, F-53B) is marketed *on* a shorter half-life, so this endpoint is the claim a replacement is sold on.

**Q4.** GenX's claimed advantage is a shorter half-life, and in the data on this disk that claim is visible and modest — see the table below. F-53B's single measured human value is the longest in the entire dataset. **So the endpoint is not merely a hazard endpoint; it is the performance claim of the replacement chemistry, which makes it a decision-maker rather than a nice-to-have.**

### Endpoint: serum elimination half-life, hours, per species / sex / route

- Route: BOTH. **Decision-maker.**
- Property type: **molecular, but only conditionally** — the molecular part is transporter and protein affinity; the species and route parts are not molecular. See the variance decomposition.
- Counts and provenance, **VERIFIED by opening `/home/claude/toxdl/pfashl/RData/Complete_Training_Data_JFW100322-noLogD.csv`**: **91 records · 11 chemicals · 1 file**. The 11: PFBA, PFHxA, PFHpA, PFOA, PFNA, PFDA, PFBS, PFHxS, PFOS, GenX, F-53B. **All 11 PFAS-like; none lightly fluorinated.** Species: rat 40, human 22, monkey 15, mouse 14. Sex: male 46, female 45. Route: oral 33, IV 32, other 26. Measured half-life spans **0.5 h to 162,060 h** (the latter F-53B in human, ≈18.5 years). **Four-bin label balance 23 / 21 / 29 / 18**, with bin boundaries ≤15.4 h, 16.7–153.6 h, 195–2,088 h, 2,088–162,060 h. The brief's "19 references" I could not verify — the reference list is in `S1_Dawson_PFAS_HL_101322.docx` and the 91-row training file carries **no per-row reference column at all, so provenance is dataset-level, not per row. That is a Rule 1 defect in the primary dataset of this endpoint.**
- **Rule 4, the decisive structure: 91 records are 11 compounds × 35 chemical-species cells, median 2 records per cell.** The chemical×species matrix is sparse — F-53B has a human value only; PFDA and PFHpA have human and rat only. **Variance decomposition of log₁₀ half-life (between-group share of total): chemical 0.571 · species 0.385 · dosing route 0.181 · sex 0.011.** Human half-lives run one to three orders of magnitude above rat for the same molecule (PFOA 30,715 h human vs 106 h rat; PFHpA 3,158 vs 2.2; PFHxA 768 vs 6.7). **Sex explains 1.1% and should be dropped as a predictor.**
- Existing model (Rule 7), **verified against the repository**: random-forest **four-bin classifier**, **no test set at all** — the paper states insufficient data were available to form one, and the repository bears this out: there is no held-out file, only `ClassificationModel_4Bin_*` and y-randomisation objects. Reported accuracy **86.1% in one place and 86.4% in another**. **15 predictors, of which 9 are physiological or categorical**: species, sex, dosing route, kidney type, three kidney-morphometry ratios (glomerular surface area / kidney weight, proximal tubule diameter, glomerular SA / proximal tubule volume), average mass, a ToxPrint ether-bond flag (`COC_aliphatic`), three endogenous-ligand similarity scores (to CAS 107-92-6 butyric acid, 142-62-1 hexanoic acid, 111-16-0 pentadecanedioic acid), **an albumin binding affinity constant, and four OPERA v2.7 predicted properties — LogP, LogVP, LogWS, LogKOA, each with its own per-row applicability-domain flag.** Descriptors recorded as required. **Public code: yes** — 12 R scripts in `CurrentScripts/`, full RData objects. **Correct y-randomisation baseline: 50.2% between chemicals within species, not the 31.7% all-values figure** — the repository stores three separate randomisation schemes (`HLHYROverall`, `HLHYRspecies`, `HLHYRchem`, each with a `_Bin` companion) and I verified they are **not** element-wise identical, which is exactly why the choice of scheme changes the baseline by 19 percentage points. Against 50.2%, an 86% accuracy on 91 records with no test set is a much smaller claim than it looks.
- **The albumin predictor, opened and counted — this is worse than the brief's "9-row albumin table" suggests.** `Predictors/Han_et al.2012_AlbuminProteinBinding_Data.xlsx` is **9 rows, 6 distinct PFAS, 3 species (human 5, cattle 3, rat 1), 2 methods (fluorescence quenching 8, size-exclusion column 1)**, Ka in M⁻¹ spanning 2,800 to 1,100,000. Binding-site stoichiometry is present on only 3 of 9 rows. **Rule 6 flag: row 1 is labelled `PFBA` in `ChemicalAbbreviation` but its `PREFERRED_NAME` is Perfluorobutanesulfonate and its CASRN 45187-15-3 is the PFBS anion — the abbreviation and the structure disagree, and it is the single largest Ka in the table.** Downstream, in the 91-row training file the `Ka_perM_SerAlb_Han` column takes **8 distinct values, one of which is literal `0` for missing** — so the model's only protein-binding input is **7 real numbers, drawn from 6 compounds across 3 species and 2 methods, with zeros imputed elsewhere.**
- **The prediction file's live trap, verified and correcting the brief.** `SupplementalMaterial/S3_Dawsonetal_PFAS_HL_101122.csv` is **356,562 rows over 6,603 distinct DTXSIDs**, and **`HalfLife.h` is populated on every single row and takes exactly FOUR distinct values — 4.943, 52.55, 782.4, 29070 hours — one per bin, i.e. bin medians from the four-class classifier.** The brief said three distinct values; in this file it is four, matching the four bins exactly. `kelim.1ph`, `CLtot.Lpkgbwpday` and `Css.mgpL` are arithmetic transforms of that same four-valued column and are therefore also four-valued. **Nothing in that file is experimental.** The per-row honesty flags are there if you read them: `ClassModDomain`, `AMAD`, and four separate OPERA applicability-domain flags. **Anyone who reads `HalfLife.h` as data has read 356,562 copies of four numbers.**
- Verdict: **DEAD VERDICT OVERTURNED. This is a DATA-ONLY death with a named mechanism (renal OAT-mediated reabsorption plus albumin/FABP binding) and a named acquisition target (transporter affinity on more compounds, in more species).** It is not principled: there is nothing wrong with the endpoint, there are 11 compounds. Confidence **VERIFIED**.
- **One honest caveat on the ionisation point, applied as instructed:** all 11 are anionic at physiological pH, and the incumbent model feeds itself **OPERA-predicted LogP and LogKOA with per-row AD flags** — i.e. the published incumbent is already using computed neutral-form partition properties on anionic species, which makes a like-for-like comparison against another computed neutral-form property **fair on the structure-matching axis**, whatever one thinks of the chemistry. I state that as the capability fact I was told to apply, and I make no assessment of whether any particular model would help.

## B2. Renal and hepatic transporter interaction — **DEATH OVERTURNED: DATA-ONLY, and it is the mechanism of B1**

**Q1.** Whether a PFAS is a substrate or inhibitor of a named transporter, measured as uptake into a transfected cell or oocyte expressing OAT1/OAT3/OAT4/URAT1/OATP1B1/1B3/1A2/NTCP, reported as Km, Ki, IC₅₀ or fold-uptake over control. Measured because it is the proximate cause of the half-life in B1.

**Q2.** The molecular event: the perfluoroalkyl anion occupies the substrate-binding cleft of a 12-transmembrane SLC-family antiporter and is translocated against a dicarboxylate gradient. The quantity is a binding affinity to a specific protein pocket, which depends on the head group's charge geometry and on chain length fitting the hydrophobic cleft — and the fit is **non-monotonic in chain length**, which is why this cannot be a simple hydrophobicity story.

**Q3.** Not a substitution endpoint. But the entire short-chain replacement strategy rests on the premise that shorter chains are reabsorbed less, so this endpoint is the mechanistic warrant for the replacement.

**Q4.** Where the premise fails: GenX is an ether-linked short-chain and its human half-life is not short in the way the premise predicts. The endpoint therefore adjudicates the replacement claim rather than just describing hazard.

### Endpoint: transporter affinity Km / Ki / IC₅₀, µM, per named transporter and species ortholog

- Route: BOTH. **Decision-maker**, because it is the causal mechanism of the decision-maker in B1.
- Property type: **molecular** — protein–ligand affinity.
- Counts: **7 PFAS × 2 transporters per the brief; I could reach no transporter dataset at all on this disk, and I verified the obvious candidate is empty.** `/home/claude/toxdl/pfashl/Predictors/` contains albumin (9 rows) and L-FABP (17 rows) but **no transporter file**.
- **The ToxCast claim, VERIFIED and sharpened.** `/home/claude/toxdl/mdc/latest/toxcast_data.csv` has **619 columns = 617 assay endpoints + index + SMILES, 8,597 compounds, 0 unparseable, 615 fluorinated** (matching the brief's 615 exactly), of which **28 PFAS-like (≥2 adjacent CF₂) and 242 CF₃-bearing** — so **ToxCast's fluorine is overwhelmingly pharmaceutical and agrochemical, not PFAS.** Searching all 617 assay names: **zero containing OAT, OATP, NTCP, SLC, URAT, BSEP, MRP, BCRP, P-gp, MATE or the word "transport".** The only two transporter-adjacent columns are **`CLD_ABCB1_48hr` and `CLD_ABCG2_48hr`**, and they are **gene-expression induction in a hepatocyte line at 48 h, not uptake function**, they measure **efflux** transporters (the wrong direction — reabsorption is uptake), and their fluorinated coverage is derisory: **ABCB1 2 active / 51 inactive / 562 untested; ABCG2 4 active / 49 inactive / 562 untested.** 91% of the fluorinated compounds were never tested in either. **Trap flagged: `ATG_Oct_MLP_CIS_up/dn` looks like an organic cation transporter and is not — it is the Oct octamer-binding transcription factor.** A name-grep for transporters in ToxCast returns false positives.
- Provenance: MoleculeNet `latest` snapshot of ToxCast; **every value is a binary hit-call at an assay-specific, concentration-range-dependent threshold**, with blanks for untested; **no per-row provenance, no concentration, no efficacy.**
- Existing model: none for PFAS transporter interaction.
- Verdict: **DEAD VERDICT OVERTURNED. DATA-ONLY death, and the most consequential one in my branch** — it is the mechanism that explains the single most important fact about PFAS, it is a clean protein–ligand affinity, and the entire public high-throughput apparatus contains not one assay for it. **The acquisition target is specific and small: OAT1/OAT3/OAT4/URAT1/OATP1B1/NTCP uptake inhibition across ~40–60 PFAS in a transfected-cell panel.** Confidence **VERIFIED** for the ToxCast absence; **REPORTED** for the 7-compound figure.

## B3. NOAEL and LOAEL — **DEATH CONFIRMED: PRINCIPLED, with a second principled layer**

**Q1.** The highest dose at which no statistically significant adverse effect was observed, and the lowest at which one was. Measured because regulatory reference doses are derived from them.

**Q2.** There is no molecular event. The *value* is determined by (i) which doses the experimenter chose, (ii) the statistical power of the group size, and (iii) which effects the study looked for. Pushing past the first answer gets you not a mechanism but a protocol: a NOAEL is **pinned to the dose ladder**, so the same substance with the same true potency yields a different NOAEL in a study with a different spacing. The brief's already-verified ECOTOX measured floors make this concrete — **threshold/NOEC floor 0.798 log units against fish LC50 0.406, EC50 0.400 and BCF 0.390**: the NOEC's reporting granularity is twice as coarse as any other endpoint in the same database, and that coarseness is the dose ladder showing through.

**Q3./Q4.** Not a substitution endpoint. And a second, independent principled defect sits on top of the first: the **regulatory-assignment layer**. Which effect is deemed "adverse", and therefore which dose becomes the NOAEL, is an expert-judgement and policy decision made by an agency, reassigned between assessments, and differing between agencies for the same study. Two studies with identical data can yield different NOAELs.

- Route: n/a. Not a decision-maker for substitution; a decision-maker for regulation.
- Property type: **not a property of a structure** — it is a property of an experimental design and then of an agency's reading of it. Two layers, both principled.
- Verdict: **DEAD VERDICT CONFIRMED, PRINCIPLED.** The right move is not to model NOAEL but to model the underlying continuous dose–response (a benchmark dose or an EC50 from the raw dose–response), which is a property of the substance. **Say that plainly: a BMD is modellable, a NOAEL is not, and they are not the same endpoint.** Confidence **VERIFIED** by reasoning; the ECOTOX floor figures are from the brief's already-verified set.

## B4. Deiodinase inhibition (3–17 compounds) — **DEATH CONFIRMED: DATA-ONLY**

**Q1.** Inhibition of DIO1/DIO2/DIO3, the selenoenzymes that convert T4 to active T3 and inactivate both. Measured because it is one of several ways a chemical can disrupt thyroid hormone economy without touching the receptor.

**Q2.** The molecular event is interference with a **selenocysteine active site** performing reductive deiodination — a selenol attacking an aryl–iodine bond. An inhibitor either occupies the iodothyronine-binding cleft or oxidises/alkylates the selenol. That is a specific and unusual chemistry: **the target is a selenium nucleophile, not a typical serine or cysteine**, and the relevant molecular quantity is a soft-electrophile reactivity toward selenium plus shape complementarity to a diphenyl-ether-shaped substrate.

**Q3./Q4.** Not a substitution endpoint.

- Route: BOTH. **Nice-to-have** — it is one of at least four thyroid-axis endpoints (TPO, TTR, DIO, NIS) and not the one with the most data.
- Property type: **molecular.**
- Counts: **3–17 compounds depending on isoform, per the brief. I found no deiodinase data on this disk, and verified ToxCast's 617 endpoints contain no DIO assay** (the name search above found none; DIO assays were added in later invitrodb versions than the MoleculeNet snapshot carries).
- Verdict: **DEAD VERDICT CONFIRMED, and it is DATA-ONLY, not principled.** The endpoint is a clean enzyme-inhibition constant with an interesting and specific mechanism; there are 3–17 compounds. With 3 compounds on an isoform nothing can be built and no y-randomisation baseline is meaningful. Lowest-priority acquisition target among the overturnable ones, because the thyroid axis already has a better-populated endpoint in TPO and hTTR. Confidence **REPORTED** for the counts, **VERIFIED** for the ToxCast absence.

## B5. PPARα activation as an EC50 regression (16 compounds) — **DEATH CONFIRMED: PRINCIPLED as a regression, DATA-ONLY as a classification. Two different verdicts on one endpoint.**

**Q1.** Transactivation of peroxisome-proliferator-activated receptor α in a reporter assay, read as an EC50. Measured because PFOA's rodent liver effects were originally attributed to PPARα, making it the canonical PFAS mode of action.

**Q2.** The molecular event is a perfluoroalkyl carboxylate occupying the PPARα ligand-binding pocket — which is a **fatty-acid pocket**, and the PFAA is a fatty-acid mimic. That is why the chain length matters and why the head group must be an acid. Pushing past: the pocket is large and promiscuous, the full agonist response requires coactivator recruitment, and **a PFAA is typically a partial agonist** — which is precisely the defect below.

**Q3./Q4.** Not a substitution endpoint, though replacement chemistries are sometimes defended on reduced PPARα activity.

- Route: BOTH. Nice-to-have.
- Property type: **molecular** (receptor binding and transactivation).
- **The principled defect, stated precisely: an EC50 is only defined if the curve reaches 50% of a defined maximum. Most of the 16 compounds never reach 50% activation.** For a partial agonist, the fitted "EC50" is either (a) extrapolated beyond the data, (b) defined against the compound's own plateau rather than a common reference agonist's maximum, so that the numbers are not on a common scale, or (c) reported as a greater-than bound. **Regressing on a mixture of those three is regressing on three different quantities.** This is not a data shortage; the quantity does not exist for most of the set.
- The correctly-posed alternative: **efficacy (percent of reference-agonist maximum at a stated top concentration) as the regression target, and a binary active/inactive hit-call as the classification target.** Those are both well-defined for partial agonists.
- Counts: no PPARα data on disk. The closest available is PPARγ, a different receptor: **Tox21 `latest`, VERIFIED — 7,831 compounds, 547 fluorinated, 26 PFAS-like; `NR-PPAR-gamma` among the fluorinated: 14 active / 388 inactive / 145 untested, i.e. 3.5% active and 27% missing.** Provenance: qHTS binary hit-calls, no per-row concentration, no efficacy, dataset-level provenance. Not a substitute for PPARα.
- Verdict: **DEAD VERDICT CONFIRMED FOR THE REGRESSION — PRINCIPLED, because EC50 is undefined for a partial agonist that never reaches 50%. SIMULTANEOUSLY OVERTURNED FOR THE CLASSIFICATION AND THE EFFICACY REGRESSION — DATA-ONLY.** This is the distinction the previous sweep collapsed, in its purest form: same assay, same compounds, one framing is a principled death and another is a data death. Confidence **VERIFIED** for the reasoning and the Tox21 counts, **REPORTED** for the 16-compound figure.

## B6. HT-H295R steroidogenesis (55 compounds at the verifiable count) — **UNRESOLVED: the file that settles it is blocked**

**Q1.** The H295R human adrenocortical carcinoma line is dosed and the 11–13 steroid hormones it secretes are quantified by LC-MS/MS, giving a multi-hormone response profile rather than one number. Measured because it detects disruption anywhere in the steroid synthesis cascade, not just at a receptor.

**Q2.** The molecular events are multiple and the assay deliberately does not distinguish them: inhibition of CYP17A1, CYP19A1 (aromatase), CYP11B1/2, 3β-HSD or 17β-HSD, or altered StAR-mediated cholesterol import. **So this is not one endpoint — it is 11–13 correlated endpoints sharing a plate**, and the hormones are stoichiometrically coupled (inhibiting aromatase raises testosterone and lowers estradiol simultaneously).

**Q3./Q4.** Not a substitution endpoint.

- Route: BOTH. Nice-to-have individually; the *profile* is more informative than any single hormone, which argues for a multi-task formulation.
- Property type: **molecular** per hormone, with the caveat that the measured quantity is a cellular output two or three steps downstream of the molecular event.
- Counts: **cannot be verified here. The brief is right that 55 is two major versions stale.** The one query that matters — how many fluorinated compounds are in HT-H295R in **invitrodb v4.3** — requires `https://clowder.edap-cluster.com/api/files/68af6b70e4b02565fc7c3a98/blob` (7.5 GB), which returns **HTTP 403 from the agent proxy: "no rule or network setting allows this host"**. The MoleculeNet ToxCast snapshot on disk contains no H295R columns.
- Verdict: **UNRESOLVED, BLOCKED. Not dead.** The structural point stands independent of the count: **it should be posed as a multi-task problem over 11–13 coupled hormones, not as 11–13 independent endpoints or as one summary score.** Confidence **UNCERTAIN** for counts.

## B7. Thyroid peroxidase inhibition (82% hit rate on a pre-enriched set) — **DEATH CONFIRMED, but reclassified: not a data death and not a principled one. The endpoint is fine; the SET is unusable.**

**Q1.** Inhibition of thyroid peroxidase, the heme enzyme that iodinates tyrosyl residues on thyroglobulin, measured by the Amplex UltraRed guaiacol-oxidation assay. Measured because it is the target of the thiourea/thioamide antithyroid drugs and the best-characterised thyroid molecular initiating event.

**Q2.** The molecular event is reduction or coordination of the **heme iron** at the peroxidase active site, or competitive consumption of the oxidising equivalent. Mechanistically the potent inhibitors are soft nucleophiles and reducing agents — thioureas, thioamides, aminophenols, resorcinols. **That is a narrow and chemically obvious class**, which is exactly why the set below is enriched.

**Q3./Q4.** Not a substitution endpoint.

- Route: BOTH. Nice-to-have.
- Property type: **molecular.**
- **The defect, stated as a third kind of verdict:** an **82% hit rate** means the tested set was selected *because* the compounds were expected to hit — a mechanistically-targeted screen, not a random sample. The consequences are specific: **(i) the base rate is meaningless, so accuracy, precision and any metric referenced to prevalence cannot be compared to any other dataset; (ii) a majority-class classifier scores 82%, so a model must clear that, not 50%; (iii) the inactive class, at 18%, is the minority and is also non-random — the inactives are near-misses from the same chemical series, which makes the problem harder than it looks, not easier; (iv) the applicability domain is the thiourea/resorcinol neighbourhood, so nothing trained on it transfers to PFAS.** None of that is a data shortage and none of it is a defect in the endpoint.
- Counts: not on disk; no TPO assay among ToxCast's 617 in the snapshot I opened.
- Verdict: **DEAD VERDICT CONFIRMED, and it is NEITHER principled NOR data-only — it is a SAMPLING death.** I am proposing this as a fourth category, because the brief's three do not cover it: the endpoint is a clean molecular quantity and there is plenty of data, but the data is a non-probability sample from a narrow chemical neighbourhood, so no honest performance figure can be quoted from it and nothing learned on it generalises. **The fix is not more data of the same kind — it is a random-sample validation set.** Confidence **REPORTED** for the 82% figure, **VERIFIED** for the reasoning.

## B8. L-FABP binding (17 rows) — **DEATH OVERTURNED: DATA-ONLY, and the data is better than "17 rows with several non-detects" implies**

**Q1.** Dissociation constant of a PFAS for human liver fatty-acid-binding protein, the abundant cytosolic carrier that shuttles fatty acids in hepatocytes. Measured because it is, with albumin, the reason PFAS distribute to liver and are retained in the central compartment rather than being filtered.

**Q2.** The molecular event is the perfluoroalkyl anion occupying L-FABP's **β-barrel lipid-binding cavity**, with the carboxylate or sulfonate head coordinating the arginine/tyrosine triad and the fluorinated tail filling the hydrophobic interior. The quantity is a **shape-and-volume fit to a closed cavity**, not a bulk hydrophobicity — and the data proves it, see below.

**Q3./Q4.** Not a substitution endpoint; it is a determinant of B1.

- Route: BOTH. **Decision-maker** in the sense that it is one of the two protein-binding terms controlling half-life.
- Property type: **molecular** — protein–ligand affinity to a defined cavity.
- Counts and provenance, **VERIFIED by opening `/home/claude/toxdl/pfashl/Predictors/Zhang et al.2013_PFAS_Protein_Dissociation Constants.xlsx`**: **17 rows, 17 distinct compounds, 1 reference (Zhang et al. 2013), 1 protein (human L-FABP), 1 species.** **12 numeric Kd with standard errors; 5 non-detects** — PFBA, PFPeA, PFHxA, 6:2 FTOH, 8:2 FTOH, recorded as the literal string `ND` in both the value and the SE column. Units µM. **All 17 are PFAS-like; 0 lightly fluorinated.** As a classification endpoint the **label balance is 12 binders / 5 non-binders.** DTXSID and CASRN present on every row, so structures are resolvable — **no Rule 6 structure defect.**
- **The finding that makes this worth overturning, and which I have not seen stated: the Kd series is strongly NON-MONOTONIC in chain length.** PFHpA 60 → PFOA 9 → PFNA 2.9 → PFDA 2.3 → **PFUnA 1.9 (minimum)** → PFDoA 2.2 → PFTeDA 10.8 → **PFHxDA 20.6** → PFOcDA 11.1 µM. Affinity improves by a factor of 30 from C7 to C11 and then **degrades by a factor of 10 from C11 to C16**. The sulfonates run in parallel and shifted: PFBS 185 → PFHxS 15.3 → PFOS 3.3. The 5 non-detects are all at the short end (C4–C6) or are neutral alcohols. **A monotonic hydrophobicity scale cannot reproduce a curve with an interior optimum.** The optimum at C11 is a cavity-volume signature: the barrel fills, then the ligand no longer fits. I report this as a property of the data and make no claim about which descriptor would capture it.
- Existing model: none on this dataset. Its downstream role is as a *predictor* candidate, which is also how the 9-row albumin table is used in B1.
- Verdict: **DEAD VERDICT OVERTURNED. DATA-ONLY death.** 17 compounds, 1 reference and 5 left-censored values is far too little to train on, but it is a clean single-laboratory single-protein series with standard errors and resolvable structures, it is mechanistically the companion to B2, and **it carries a non-monotonic shape that is a hard test for any model.** Treat it as a validation set and an acquisition template, not as a dead end. **The acquisition target is the same campaign as B2: expand L-FABP and albumin affinity to the same 40–60 PFAS panel.** Confidence **VERIFIED**.

## B9. Epidemiological endpoints — **DEATH CONFIRMED: PRINCIPLED. Do not revive.**

**Q1.** A regression coefficient relating serum PFAS concentration to a health outcome in a human cohort — birth weight per ng/mL, cholesterol slope, hazard ratio for an incident disease.

**Q2.** There is no molecular event behind the *coefficient*. The coefficient is a property of the cohort: it is conditioned on that cohort's confounding structure, its exposure range, its covariate adjustment set, its measurement error in exposure, and — for several PFAS outcomes — on pharmacokinetic confounding, where the physiology that causes the outcome also alters the serum concentration, so the arrow can run backwards. A different cohort with identical biology yields a different coefficient.

**Q3./Q4.** n/a.

- Property type: **not a property of a structure, and not even a property of a molecule — a property of a population.**
- Verdict: **DEAD VERDICT CONFIRMED, PRINCIPLED.** Agreeing with the previous sweep. The chain that proves it is Q2: there is no molecular quantity at the end of it, so there is nothing a structure-based model could be a model *of*. No amount of data fixes this; more cohorts give more coefficients, each a property of its own cohort. Confidence **VERIFIED** by reasoning.

---

# PART C — SUMMARY TABLES

## C1. Dead verdicts OVERTURNED (4)

| Endpoint | Kind of death | The chain in one line |
|---|---|---|
| **Serum elimination half-life** | **DATA-ONLY** | Long because of renal OAT-mediated reabsorption plus albumin/FABP retention → molecular event is transporter and protein affinity → 91 records / 11 compounds / 0 per-row references, chemical explains 57% and species 39% of log-variance, model has no test set and the correct y-randomisation baseline is 50.2% |
| **Renal and hepatic transporter interaction** | **DATA-ONLY, highest consequence** | Perfluoroalkyl anion occupies an SLC-family substrate cleft and is translocated → clean protein–ligand affinity → 7 PFAS × 2 transporters, and **zero OAT/OATP/NTCP/SLC/URAT/BSEP assays among ToxCast's 617, verified**, with the only two transporter-adjacent columns being efflux *gene expression* tested on 53 of 615 fluorinated compounds |
| **L-FABP binding** | **DATA-ONLY** | PFAA fills a β-barrel cavity with head-group coordination → shape-and-volume fit, proven by a **non-monotonic Kd series with an interior optimum at C11** → 17 compounds, 12 numeric + 5 non-detects, 1 reference, 1 protein |
| **PPARα — the classification and efficacy framings only** | **DATA-ONLY** | PFAA as fatty-acid mimic in the PPARα pocket → partial agonism → EC50 undefined (principled, see C2) **but** a binary hit-call and a percent-of-reference-maximum efficacy are both well-defined and were never attempted |

## C2. Dead verdicts CONFIRMED, classified (6)

| Endpoint | Classification | Why |
|---|---|---|
| **Epidemiological endpoints** | **PRINCIPLED** | A cohort regression coefficient is a property of a population; the Q1–Q4 chain terminates with no molecular quantity |
| **NOAEL / LOAEL** | **PRINCIPLED, two layers** | Pinned to the experimenter's dose ladder *and* to an agency's adverse/not-adverse assignment. The ECOTOX NOEC reporting floor of 0.798 log units, twice every other endpoint's, is the dose ladder made visible. **A benchmark dose is modellable; a NOAEL is not, and they are different endpoints** |
| **PPARα as an EC50 regression** | **PRINCIPLED** | Most of the 16 never reach 50% activation, so the fitted EC50 is variously extrapolated, self-referenced or a bound — three different quantities in one column |
| **Thyroid peroxidase inhibition** | **SAMPLING — a fourth category the brief's three do not cover** | Endpoint is clean, data is plentiful, but an 82% hit rate on a mechanistically pre-enriched set means the base rate is meaningless, the majority-class baseline is 82%, the 18% inactives are non-random near-misses, and the applicability domain is the thiourea/resorcinol neighbourhood. **The fix is a random-sample validation set, not more data** |
| **Deiodinase inhibition** | **DATA-ONLY, lowest priority** | Selenocysteine-active-site interference is a genuine and unusual molecular event; there are 3–17 compounds per isoform, and the thyroid axis already has better-populated endpoints |
| **Coefficient of friction / wear; spectral radiant intensity and burn rate** (E14, E34, E35) | **PRINCIPLED** | Properties of a particle morphology, a formulation and a surface pair. PTFE and boron nitride reach the same number by unrelated mechanisms |

## C3. Where no replacement route exists at all

1. **Perfluorocarbon liquids for oxygen transport** — blood substitution, liquid ventilation, organ perfusion, bioreactor oxygen carriers. No non-fluorinated liquid is within an order of magnitude on O₂ solubility. Two use categories (Medical utensils, Biotechnology) converge here.
2. **¹⁹F as an NMR reporter nucleus** — no other nucleus combines 100% natural abundance, spin ½, high gyromagnetic ratio and zero biological background.
3. **Fluorous-phase orthogonality** — a perfluorinated solvent immiscible with both water and hydrocarbon has no non-fluorinated analogue; this is also the mechanism behind cosmetic transfer resistance (E15), so the cosmetic case and the fluorous-chemistry case are the same physics in two markets.
4. **Electron-capture detection at ppq** (E31) — no hydrocarbon has the electron affinity.
5. **Dynamic surface tension below ~22 mN/m at 10–100 ms** (E22) — siloxanes reach the equilibrium value and fail the kinetic one. **This is the clearest quantified PFAS-free failure in my branch and the endpoint for it does not exist in any dataset.**
6. **MTV decoy-flare output** — no non-fluorinated composition matches 3–5 µm radiance, ignition reliability and storage life together, though the endpoint that proves it is itself a principled death.
7. Partial: **retinal tamponade** — silicone oil replaces PFC for one retinal quadrant and cannot for the other, because its density is below water's rather than above.

## C4. Endpoints that are ML-buildable with data verified in hand

| Endpoint | File | Total | Fluorinated | PFAS-like | Label balance |
|---|---|---|---|---|---|
| Honeybee LD50 (binary) | `/home/claude/x_dl/apistox.csv` | 1,035 | 184 | 6 | all 296/739; **F 38 toxic / 146 non-toxic** |
| Human + rat microsomal CL_int, MDR1-MDCK ER, solubility, PPB | `/home/claude/x_dl/adme.csv` | 3,521 | 644 | 0 | continuous; F coverage 566/558/491/401/58/49 |
| BACE-1 pIC50 and class | `/home/claude/toxdl/mdc/latest/bace.csv` | 1,513 | **761 (50.3%)** | 0 | all 691/822; **F 431/330** |
| OH-radical rate constant k_OH | `/home/claude/atmvockin_F_OH.csv` | 289 | **289** | **100** | continuous; **left-censored at 1e-20** |
| Hansen δD/δP/δH | `dl/hsp2/repo/data/HSP_SMILES.csv` | 1,192 | 67 | 12 | continuous; label floor ≈0.6–1.4 MPa^0.5 |
| Hansen δD/δP/δH (4 overlapping tables) | `hunt/pkgs/chem/chemicals/Misc/*hansen*.tsv` | 2,460 rows → **1,294 CAS** | 76 | 14 | **745/900 identical across sources — copies, no independent reference count; 85 CAS unmappable** |
| Henry's law constant, **measured only** | `henry_raw/.../henry_5.0.0.sqlite` | 46,434 rows / 10,173 species | **measured: 233 rows, 114 species, 76 refs** (vs 486 species if you include QSPR) | — | continuous; **61.9% of all rows are QSPR** |
| NF/RO rejection | `memb/.../R2_A01_row_level_eligibility_log.csv` | 2,424 rows / **37 PFAS** / 112 membranes / 61 studies | 37 | 37 | continuous; **307 right-censored (12.67%)**, truncated ≥0.50 |
| Tox21 12 nuclear-receptor/stress panels | `toxdl/mdc/latest/tox21.csv` | 7,831 | 547 | 26 | per panel; **F PPARγ 14/388 + 145 untested** |
| ToxCast 617 binary hit-calls | `toxdl/mdc/latest/toxcast_data.csv` | 8,597 | 615 | **28** | binary per assay; **242 of 615 are CF3-bearing, i.e. pharma/agro fluorine** |
| SIDER / ClinTox | `toxdl/mdc/latest/` | 1,427 / 1,484 | 164 / 167 | 2 / 4 | SIDER 27 columns, 2%–57% positive; ClinTox F 144/23 and 141/26 |
| HIV replication inhibition | `toxdl/mdc/latest/HIV.csv` | 41,127 (7 unparseable) | 2,124 | 42 | **F 85 active / 2,039 inactive** |
| Surfactant CMC and air–water ST at CMC | `surfpro_annotated.csv` | 1,503 | 51 | 51 | continuous; **CMC 50, ST-at-CMC only 18, 9 references, 4 mixtures** |
| Lipophilicity (logD 7.4) | `toxdl/mdc/latest/Lipophilicity.csv` | 4,200 | 901 | 1 | continuous |

## C5. Live Rule 1 traps I verified on this disk

1. **`HalfLife.h` in `S3_Dawsonetal_PFAS_HL_101122.csv`: populated on all 356,562 rows, 6,603 distinct chemicals, and takes exactly FOUR distinct values (4.943, 52.55, 782.4, 29070 h) — bin medians from a four-class classifier.** The brief said three; it is four, one per bin. `kelim.1ph`, `CLtot` and `Css` are transforms of the same four-valued column.
2. **Sander Henry's law v5.0.0: 28,735 of 46,434 rows (61.9%) are `htype = Q`, QSPR output; only 3,791 are `M`, measured; 72 are `W`, flagged wrong; 2,467 are `X`, original paper unavailable.** Provenance is per row, and the fluorinated headline of 486 species becomes **114 species / 233 rows / 76 references** when restricted to measured.
3. **Four Hansen tables are largely copies, not independent sources: 745 of 900 shared CAS agree to the last digit on δD.** Reported as 2,460 "data points", they are 1,294 CAS. 85 have no resolvable structure.
4. **`Ka_perM_SerAlb_Han` in the half-life training file takes 8 distinct values across 91 rows, one of which is a literal `0` standing for missing** — 7 real numbers from 6 compounds, 3 species, 2 methods. And the source table's row 1 is labelled `PFBA` while its name and CASRN are **PFBS** (Rule 6).
5. **`ATG_Oct_MLP_CIS_up/dn` in ToxCast is the Oct transcription factor, not an organic cation transporter** — a name-grep for transporters returns false positives.
6. **ApisTox's per-row `source` column shows only PPDB (95) and ECOTOX (89) among the fluorinated rows — two secondary compilations, so no usable independent reference count**, exactly the Caco-2 pattern. Its `year` spans 1874–2023 and its single binary `label` pools contact (122), oral (52) and other (10) exposure routes.
7. **The membrane-rejection censoring is recorded in a separate `LOQ_flag` column** (307 of 2,424 right-censored), and the response is simultaneously truncated below by the ≥0.50 eligibility rule — censored above, truncated below, inside a band of mean 0.913 ± 0.100.
8. **SurfPro ships `surfpro_imputed.csv` alongside the measured files** — model-filled values in a sibling file with the same schema.
9. **`atmvockin_F_OH.csv`'s low end is a censoring floor, not a measurement**: 1×10⁻²⁰ cm³ molecule⁻¹ s⁻¹ is an upper-limit placeholder for species that do not react with OH, and they are precisely the species the Tracing-and-tagging item cares about.
10. **MoleculeNet's `bace.csv` has a `Model` column carrying the authors' own train/valid/test assignment** — re-splitting it and comparing to published numbers is a leak in the opposite direction.

## C6. Incumbent descriptors recorded, as required (no evaluation offered)

- **PFAS NF/RO rejection AFT model**: 13 features, **3 molecular — `volume_Å3`, `dipole_debye`, `pKa`** — and 10 membrane/operating. Mean |SHAP| over 5 folds: volume **0.30–0.42**, dipole **0.012–0.067**, pKa **0.007–0.027**. Its own published baseline variants are "2-feature AFT (PFAS volume + water permeance)" and **"Empirical AFT (logP + PFAS volume)"**, scoring study-blocked R² **−0.208** and **−0.338** against the training-mean's −0.023.
- **Dawson/Wambaugh serum half-life classifier**: 15 predictors — species, sex, dosing route, kidney type, 3 kidney-morphometry ratios, average mass, a ToxPrint aliphatic-ether flag, 3 endogenous-ligand similarity scores, albumin Ka, and **4 OPERA v2.7 predicted properties (LogP, LogVP, LogWS, LogKOA), each with its own per-row applicability-domain flag.**
- **PFAS soil-sorption model** (from the brief's already-verified set): takes **XLogP3, a predicted descriptor**, as an input.
- **hTTR incumbent**: LDA + MLR on **purely topological PaDEL autocorrelation descriptors with no electronic term**.
- **ApisTox winning baseline**: plain molecular fingerprints, beating every GNN and pretrained model.
- **hsp2 Hansen models**: XGBoost on a computed descriptor table (`HSP_descriptors_NO_ERRS_ZEROS.csv`) and a GNN on the graph, one model per Hansen component.

## C7. Could not reach — exact URLs

| Target | Exact URL | Proxy response |
|---|---|---|
| **invitrodb v4.3 summary archive** (7.5 GB) — settles the HT-H295R fluorinated count, which the 55 figure is two major versions stale on | `https://clowder.edap-cluster.com/api/files/68af6b70e4b02565fc7c3a98/blob` | **403, "agent proxy: no rule or network setting allows this host"** |
| **NICEATM LLNA database** — the only file that settles skin sensitisation, the decision-maker for the heaviest use category in my branch (Personal care, SI 290) | `https://ntp.niehs.nih.gov/iccvam/methods/immunotox/niceatm-llnadatabase-23dec2013.xls` | **403 CONNECT tunnel failed** |
| **ChEMBL release 37** — hERG `CHEMBL240`, CYP3A4 `CHEMBL340`, CYP2D6 `CHEMBL289`, CYP2C9 `CHEMBL3397`; one query each returns the fluorinated count | `https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL240&standard_type=IC50&canonical_smiles__contains=F` (and `/status.json`) | **403 CONNECT tunnel failed** |
| **NIST ThermoML archive** — needed for E1 (O₂/CO₂ in perfluorocarbons), E2, E15, E24 | `https://trc.nist.gov/ThermoML/` and `https://data.nist.gov/` | **403** |
| PubChem PUG-REST (for CAS→structure gap-filling on the 85 unmapped Hansen CAS) | `https://pubchem.ncbi.nlm.nih.gov/rest/pug/...` | **403** |
| Zenodo, Hugging Face, GitHub API, codeload | `https://zenodo.org/api/...`, `https://huggingface.co`, `https://api.github.com`, `https://codeload.github.com/...` | **403 / 000** |

**Reachable in this session: `raw.githubusercontent.com` (200) and `files.pythonhosted.org` only.** So any acquisition must either go through a raw GitHub path or be done in a session with a wider allowlist. **`reports/27_thermoml_compounds.csv` does not exist and no ThermoML XML is on disk**, so the single highest-value question in my branch — whether O₂/CO₂ solubility in perfluorocarbons is already in hand — remains open, and the sweep script that would answer it (`/home/claude/opera/scripts/thermoml_sweep.py`) is sitting ready with no archive to run against.

## C8. Two things worth carrying to the main session, both learned from files on this disk, not from memory

- **Three use categories (Medical utensils, Biotechnology, and the oxygen-carrier part of Pharmaceutical industry) converge on one endpoint — O₂/CO₂ solubility in perfluorocarbon liquids — and it has no replacement route at all and no data in hand.** It should be ranked first, ahead of anything in the toxicology list.
- **Three use categories (Medical utensils, Pharmaceutical industry, Food production) converge on one *gate* endpoint — a neutral-species extractables/migration partition coefficient against an analytical evaluation threshold or specific migration limit.** It is the decision-maker for the PFAS-free route in all three, and it is the one place in my branch where a neutral-form partition model is structurally matched to the problem without any ionisation caveat. No data for it is on disk either.

Nothing in the user's memory store bore on this task, and I read nothing from it into this report.