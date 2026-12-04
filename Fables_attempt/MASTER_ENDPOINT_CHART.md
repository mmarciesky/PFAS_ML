# Master endpoint chart — PFAS and PFAS-free alternatives

**Inclusion rule: a target is in this chart if it matters to the application,
whether or not an ML model can be built for it, and whether or not any of the
seven DFT models would help.** The parts the tools cannot touch are marked as
such rather than omitted. A chart containing only the convenient entries would
be misleading.

**Status.** This version is built from twenty rounds of verified work in
`ENDPOINT_CATALOGUE.md`. Four agents are sweeping consumer/surface
applications, industrial/technical applications, environmental fate and
biodegradation, and regulatory rating factors; their findings merge in next,
and an auditor then challenges every row. **Treat this as the spine, not the
finished chart.**

## Column key

- **Route** — PFAS = matters for the fluorinated route; FREE = matters for the
  fluorine-free/alternative route; BOTH.
- **Type** — *single* (predictable from one structure) · *two-body* (needs the
  partner as a feature: fuel, polymer, species, soil, membrane) · *derived*
  (computed from other predictable quantities) · *formulation* (depends on the
  mixture, cure, substrate) · *process* (depends on equipment/conditions) ·
  *morphology* (depends on roughness, crystallinity, thickness) ·
  *composite* (a decision rule built from other endpoints).
- **ML?** — YES · CAVEAT · NO.
- **DFT help** — DIRECT (definitional or first-principles) · INDIRECT (real
  mechanistic argument) · WEAK (plausible) · NONE.
- **Floor** — measured irreducible MAE in log units where we have it. This is
  the number that decides whether an effect is detectable at all.

---

## 1. Firefighting foam (AFFF, AR-AFFF, fluorine-free F3)

| Target | Route | Type | ML? | Data (fluorinated / total) | Incumbent | DFT help | Verdict |
|---|---|---|---|---|---|---|---|
| **Spreading coefficient** S = γ_fuel − γ_soln − γ_IF, MIL-F-24385D, min 3 mN/m on cyclohexane | PFAS | derived | CAVEAT | ~7 formulations in papers; computed, not measured | none | logKaw INDIRECT via γ | **PURSUE-IF** — two of three terms are tractable |
| **Surface tension at CMC (γ_CMC)** | BOTH | single | **YES** | SurfPro 18 / 932; CC0 pure-liquid set 93 fluorinated cmpds | SurfPro RF/Ridge on **Morgan + RDKit** | logKaw INDIRECT, dipole WEAK | **PURSUE** |
| **CMC** | BOTH | single | **YES** | SurfPro **50 / 1,359**, 189 refs, per-value DOIs | **Klevens: log CMC = A − B·n_C (one descriptor)** | logKow DIRECT-ish (tail transfer free energy) | **PURSUE** |
| Γmax (surface excess), Area_min | BOTH | single | YES | SurfPro 18 / 700 and 18 / 679 | same | dipole INDIRECT (head-group hydration) | PURSUE |
| pC20 (surfactant efficiency) | BOTH | single | CAVEAT | SurfPro **6** / 636 | same | logKow WEAK | BACKLOG — 6 fluorinated |
| Π_CMC (surface pressure at CMC) | BOTH | single | CAVEAT | SurfPro 6 / 707 | same | NONE | BACKLOG |
| **Interfacial tension vs fuel (γ_IF)** | PFAS | **two-body** | CAVEAT | NRL 89 measurements, formulation-level | none | logKow INDIRECT | PURSUE-IF — needs fuel as a feature; has an **optimum, not a minimum** |
| Dynamic surface tension (ms timescale) | PFAS | single (kinetic) | **NO** | essentially none | none | NONE | **DEAD** — no single-molecule label; the film must form in milliseconds and this is a transport property |
| Vapour sealing / flashing resistance | PFAS | formulation | **NO** | pass/fail only | none | NONE | **DEAD** as a regression target — but note positive S is **necessary not sufficient**: fluorine-free foams with S > 0 still failed to seal |
| Fuel pickup, burnback time, 25% drainage | BOTH | formulation | **NO** | NRL 211 pool-fire profiles | none | NONE | **DEAD** |
| Fire extinction time (19 cm heptane/gasoline) | BOTH | formulation | **NO** | NRL 136 heptane + 75 gasoline | none | NONE | **DEAD** — the thing the customer buys, and not molecular |

**Licence constraint:** SurfPro is **CC BY-NC-SA 4.0** — non-commercial and
ShareAlike. Decide this before building on it.

**Mechanism note for the FREE route.** Fluorine-free foams suppress fire by a
*different* mechanism; the sealability literature finds film formation plays no
role in their suppression. So spreading coefficient is the right target for
**partially fluorinated** alternatives and the **wrong** target for genuinely
fluorine-free ones. Calibration: AFFF on heptane gives S ≈ 1.1 mN/m, on diesel
≈ 10. Heptane is the hard case and the margin is thin, so ±1 mN/m of
prediction error flips the answer.

---

## 2. Textiles, paper, coatings, adhesives, food contact

| Target | Route | Type | ML? | Data | Incumbent | DFT help | Verdict |
|---|---|---|---|---|---|---|---|
| **Hansen δP** (polar cohesive term) | BOTH | single | **YES** | **63 / 1,192** (38 at ≥3 F), **MIT licence** | Mordred 869-desc, δP R²=0.82 RMSEP 2.10 | **dipole DIRECT** — δP is dipole²/molar volume *by construction* | **PURSUE** — the only definitional claim any of the seven has |
| Hansen δD (dispersion) | BOTH | single | YES | same file | δD R²=0.85 RMSEP 0.72 | gap INDIRECT via polarisability | PURSUE |
| Hansen δH (H-bonding) | BOTH | single | YES | same file | δH R²=0.80 RMSEP 2.22 | NONE | leave to baseline |
| **Food-contact diffusion coefficient D(P)** | BOTH | two-body | CAVEAT | no machine-readable compilation found | **Piringer AP-value: molecular weight alone** — weakest incumbent in the catalogue | logKow WEAK, gap NONE | **PURSUE-IF** — huge opportunity, data is the blocker |
| Food-contact partition K(P,F) | BOTH | two-body | CAVEAT | not located | pp-LFER | logKow DIRECT | PURSUE-IF |
| Contact angle (real/rough surfaces) | BOTH | **morphology** | **NO** | abundant and useless | none | NONE | **DEAD** — structure-insensitive. Coatings hit 14–16 mN/m "almost independently from the molecular weight of the starting fluorinated oligomer"; fluorinated segments segregate to the interface and saturate the property |
| Critical surface tension (smooth spin-coated film) | BOTH | single | CAVEAT | no compilation exists; one group, a handful of compounds | none | gap WEAK | BACKLOG |
| Oil-repellency grade (AATCC), wash fastness, stain resistance, abrasion | BOTH | formulation | **NO** | none molecular | none | NONE | **DEAD** |

---

## 3. Refrigerants, blowing agents, heat-transfer fluids

| Target | Route | Type | ML? | Data | Incumbent | DFT help | Verdict |
|---|---|---|---|---|---|---|---|
| **Radiative efficiency** (W m⁻² ppb⁻¹) | BOTH | single | **YES** | **>200 compounds** (Hodnebrog 2013/2020), +~500 spectra, +45 new | radiative transfer from spectra | **dipole INDIRECT** — RE depends on dipole *derivatives*, not the static dipole | **PURSUE** |
| **Atmospheric lifetime** | BOTH | single | **YES** | same tables | WMO assessments | **BDE DIRECT** (OH abstraction ← C–H strength) | **PURSUE** |
| GWP(20/100/500) | BOTH | derived | YES | same | derived from RE + lifetime | inherits both | PURSUE |
| ODP | BOTH | single | CAVEAT | ASHRAE 34 / ISO 817 tables, uncounted | — | NONE | BACKLOG |
| **Lower flammability limit (ASTM E-681)** | **FREE especially** | single | **YES** | ASHRAE 34 / ISO 817, **uncounted** | ASHRAE class 1/2L/2/3 | BDE INDIRECT | **PURSUE** — the binding constraint on low-GWP replacement: most HFOs are A2L |
| **Heat of combustion** (2L/2 boundary = 19 MJ/kg) | FREE | single | YES | same tables | — | **BDE INDIRECT** (difference of bond enthalpies) | PURSUE |
| **Laminar burning velocity** | FREE | single | YES | same tables | — | **BDE INDIRECT** — flame radical chemistry is H abstraction, same physics as atmospheric OH | PURSUE |
| Boiling point, critical T/P, ΔH_vap, acentric factor | BOTH | single | **YES** | 1,766 chemicals (ASHRAE + NIST); Tb 1,016, Tc 336, Pc 321, ΔH_vap 158, ω 227 | **GC-GPR, R² 0.88 Tb down to 0.47 for ω** | **dipole DIRECT** (cohesive energy), gap INDIRECT, logKaw INDIRECT on Tb | **PURSUE** — ω at R² 0.47 is wide open |
| Thermophysical EOS properties | BOTH | single | **NO** | REFPROP 147 fluids, **"does not contain critically evaluated experimental data"** | Helmholtz EOS | NONE | **DEAD** |
| TFA formation yield from HFO degradation | BOTH | single | ? | *agent chasing* | — | BDE INDIRECT | pending |

---

## 4. Electronics, dielectrics, optics

| Target | Route | Type | ML? | Data | Incumbent | DFT help | Verdict |
|---|---|---|---|---|---|---|---|
| **Static dielectric constant** (polymer) | BOTH | single (repeat unit) | **YES** | PolyOmics **3,995 fluorinated structures** (computed); 439 polyimides (exp); Polymer Genome 9 frequencies 60 Hz–10¹⁵ Hz | Polymer Genome GPR | **dipole DIRECT** (Onsager/Kirkwood) | **PURSUE** — and the nine-frequency set separates orientational from electronic polarisation, so it discriminates dipole from gap |
| **Refractive index** | BOTH | single | **YES** | PolyOmics 5,730 rows; PI1070 137 fluorinated | Lorentz–Lorenz | **gap DIRECT** via polarisability | **PURSUE** |
| **sp_ele / sp_vdw** (cohesive energy decomposition) | BOTH | single | **YES** | PolyOmics **3,595** (computed) — 95× the Hansen experimental set | none | dipole DIRECT on sp_ele; gap INDIRECT on sp_vdw | **PURSUE** with leakage handled |
| Plasma etch rate, selectivity, outgassing | PFAS | **process** | **NO** | data indexed by process conditions | none | NONE | **DEAD** — etch rate is a property of the plasma, not the molecule |
| Dielectric breakdown strength, thermal endurance | BOTH | **morphology** | **NO** | 14 commercial films | none | NONE | **DEAD** |

**Leakage warning on PolyOmics and PI1070:** both ship `qm_homo`, `qm_lumo`,
`qm_dipole` and `qm_polarizability` columns — four of the seven models'
outputs, computed by the same pipeline that produced the targets. Either drop
every `qm_` column, or keep them deliberately as a **ceiling reference** (train
once with true QM values, once with his predictions; the gap measures what his
models' error costs downstream).

---

## 5. Energy storage and electrochemistry

| Target | Route | Type | ML? | Data | Incumbent | DFT help | Verdict |
|---|---|---|---|---|---|---|---|
| **Reduction potential of perfluoroalkyl halides** | PFAS | single | **YES** | **45 entries, ~100% fluorinated**, measured, one lab, CC BY 4.0 | **none published** | **reduction potential DIRECT + BDE DIRECT** — dissociative reduction, so peak potential depends on the breaking bond's BDE | **PURSUE** — the only experimental fluorinated electrochemical data that exists |
| Experimental oxidation potential | BOTH | single | CAVEAT | 592 molecules, 74 refs, 155 with replicates → **floor measurable**; fluorinated count unknown; CSV inside a 2.6 GB tarball | XGBoost/KRR MAE 0.15 V on ACSF+XTB+MORDRED | ox potential DIRECT, gap INDIRECT | PURSUE-IF — count the fluorinated members |
| Electrochemical stability window | BOTH | two-body | CAVEAT | OROP 193 experimental, fluorinated uncounted | — | ox + red potential DIRECT | PURSUE-IF |
| OxPot | — | single | **NO** | 15,238 molecules, **ZERO fluorinated** | — | — | **DEAD** — verified myself; the largest open oxidation-potential set has no fluorine |
| Proton conductivity (PEM) | BOTH | two-body | **NO** | 2,454 rows but **16 fluorinated molecules** of 93 | — | WEAK via acidity | **DEAD** |

---

## 6. Environmental fate and partitioning

| Target | Route | Type | ML? | Data | Floor | Incumbent | DFT help | Verdict |
|---|---|---|---|---|---|---|---|---|
| **logKow** | BOTH | single | **YES** | **OPERA 1,186 / 13,963, 121 refs** | not measurable (no replicates) | **OPERA weighted kNN, 9 desc** | **logKow DIRECT** | **PURSUE FIRST** |
| **Henry's law constant / logKaw** | BOTH | single | **YES** | **Sander 114 measured fluorinated species, 75 refs** (486 fluorinated total, >half QSPR-flagged) | **0.254** | — | **logKaw DIRECT** | **PURSUE** |
| **Atmospheric OH rate constant** | BOTH | single | **YES** | AtmVOCkin **289**; OPERA AOH **96 / 692, 86 refs** — an independent external test set | not yet measured | SAR / group additivity | **BDE DIRECT**, gap INDIRECT | **PURSUE** |
| Vapour pressure | BOTH | single | **YES** | OPERA **234 / 2,819, 67 refs**, 21 orders of magnitude | — | — | logKaw INDIRECT | PURSUE — **but see circularity caution** |
| Water solubility | BOTH | single | **YES** | OPERA **330 / 5,269, 74 refs** | — | — | logKow INDIRECT | PURSUE — same caution |
| Melting point | BOTH | single | YES | OPERA **627 / 8,698, 602 refs** | — | — | WEAK (packing) | BACKLOG — largest count, weakest mechanism |
| Boiling point | BOTH | single | YES | OPERA **470 / 5,434, 417 refs** | — | — | dipole INDIRECT | BACKLOG |
| **BCF** | BOTH | two-body (species) | **YES** | ECOTOX **85 cmpds / 83 species**; OPERA 14 | **0.390** | **logKow regression — known to fail on PFAS (protein binding, not lipid)** | **logKow DIRECT** | **PURSUE** — best-conditioned fluorination spread in the catalogue (21/20/21/23 across bins) |
| Koc soil sorption | BOTH | two-body (soil OC) | CAVEAT | OPERA 48 / 728, **only 7 refs** | — | logKow regression | logKow DIRECT | BACKLOG — 7 references |
| pKa | BOTH | single | YES | OPERA 115 / 6,503, 78 refs | — | — | WEAK | BACKLOG |
| Ready biodegradability | BOTH | single | CAVEAT | OPERA 30 / 1,603 | — | BIOWIN | BDE WEAK | BACKLOG |
| Biodegradation half-life | BOTH | single | **NO** | OPERA **0 fluorinated** / 150 | — | — | — | **DEAD** on that source |
| **Reductive defluorination (deF%)** | PFAS | single | CAVEAT | Bentel 30 values / 34 structures, but PFCA deF% **flat at 51–59% for n=2–10** → effective K only 6–10 | — | — | **BDE DIRECT** | PURSUE-IF — as mechanism demonstration, not regression |
| Thermal destruction / mineralisation | PFAS | single | **NO** | **2 compounds** | — | — | **BDE DIRECT** | **DEAD** — mechanistically the best BDE fit in the catalogue and the data does not exist |
| Octanol-air (KOA) | BOTH | single | **NO** | OPERA **1 fluorinated** / 270 | — | — | logKaw DIRECT | **DEAD** |
| Membrane rejection (NF/RO) | BOTH | two-body | CAVEAT | 37 cmpds / 118 membranes / 62 studies; label ceiling, median rejection 0.948 | — | **SI already ships logP and dipole_debye** | — | BACKLOG — incumbent already has two of the seven |
| Anion-exchange selectivity | PFAS | two-body | **NO** | **9 compounds** | — | **chain length within class, near-perfectly log-linear** | — | **DEAD** — and valuable as the catalogue's *control case*: proof that "simple descriptor insufficient" is a falsifiable claim, not a universal one |

---

## 7. Toxicology and biological partitioning

| Target | Route | Type | ML? | Data | Floor | Incumbent | DFT help | Verdict |
|---|---|---|---|---|---|---|---|---|
| **hTTR binding EC50** (transthyretin) | BOTH | single | **YES** | **75 compounds**, 12 concentrations, fluorination 1–14 C | **0.041** — cleanest in the catalogue | **multilinear on 24 compounds (Weiss)** | **dipole INDIRECT** (head-group electrostatics in the T4 channel), logKow INDIRECT | **PURSUE** — noise is 6.4% of signal |
| Albumin binding | BOTH | single | YES | 65 PFAS, 20 classes | — | published SVR R² 0.854 | logKow INDIRECT | PURSUE |
| Membrane–water / protein–water (Chen) | BOTH | two-body | YES | 60 PFAS, ~7 head-group families | — | **linear regression on fluorinated carbon number** | logKow DIRECT | PURSUE |
| **Pooled acute fish LC50** | BOTH | two-body (species) | **YES** | ECOTOX **165 cmpds / 62 species / 206 studies** | **0.406** | **ECOSAR — EPA's own regulatory class-based logKow regression** | logKow DIRECT | **PURSUE** — beating a regulatory incumbent is worth more than an academic one |
| EC50 *Daphnia magna* / green algae | BOTH | two-body | YES | 109 / 120 fluorinated cmpds, 68 / 60 studies | 0.400 | ECOSAR | logKow DIRECT | PURSUE |
| NOEC / LOEC / NOEL | BOTH | two-body | CAVEAT | largest cells (up to 220 cmpds) | **0.798** | ECOSAR | logKow WEAK | BACKLOG — **a NOEC is pinned to the experimenter's dose ladder, not to the chemical** |
| Placental / breast-milk transfer | BOTH | two-body | CAVEAT | 19–23 compounds; published relationship is **non-monotone in chain length** | — | chain length | logKow DIRECT | BACKLOG — clearest "simple descriptor provably insufficient" statement found |
| Brain-to-serum ratio, blood–CSF | BOTH | two-body | **NO** | 43 analysed, 5–11 reliable | — | carbon number | logKow DIRECT | **DEAD** standalone — use as external validation |
| Deiodinase (DIO1/2/3, IYD) inhibition | BOTH | single | **NO** | **3–17 compounds per enzyme**, replicate ranges 4–5× worse than hTTR | — | none | **reduction potential DIRECT + gap DIRECT** — reductive deiodination at a selenocysteine site | **DEAD** — the ideal mechanism for the orphaned redox models, and the data does not exist. **This has to be generated, not found** |
| PPARα / PPARγ activation | BOTH | single | **NO** | **16 compounds**, 4 concentrations, most never reach 50% activation, two homologous series | — | — | NONE | **DEAD** |
| Mitochondrial membrane toxicity | BOTH | single | **NO** | 8 compounds, one homologous series | — | — | NONE | **DEAD** |
| In vivo apical toxicity (carcinogenicity, renal, repro, neuro, immuno, hepato, developmental) | BOTH | process | **NO** | 2–14 distinct PFAS *per effect* across a 358-study review | — | — | NONE | **DEAD** |
| Immunotoxicity | BOTH | — | **NO** | **EPA's critical effect is epidemiological, not molecular** | — | — | NONE | **DEAD** — no structure-activity target exists |

---

## Cross-cutting cautions

**1. Possible circularity in logKaw.** K_aw = P_vap/(S·RT). If the logKaw
model was trained on data *derived* from vapour pressure and aqueous
solubility, then a "win" on OPERA's VP (234 fluorinated) or WS (330) would be
circular. **Audit the logKaw training set's provenance before claiming
anything on a volatility endpoint.** This affects three rows above.

**2. Reference count bounds the claim, not row count.** PolyOmics (3,995
structures), PI1070 (1,077) and Hansen (1,192) each rest on effectively **one**
source campaign. SurfPro's 189 distinct studies and OPERA logP's 121 are the
only genuinely multi-study fluorinated sets. A cluster-level bootstrap should
treat a single-campaign dataset as K ≈ 1 for anything varying by lab or method.

**3. Provenance is the column that decides everything.** Over half the
fluorinated Henry's law values were QSPR-calculated; OxPot's 15,238 are DFT;
PolyOmics is entirely MD+QM; the CEMP platform is ~85% AI-predicted. Without a
per-row provenance column, a dataset's count means nothing. Interrogate every
source for one before believing its size.

**4. Five ways an endpoint fails.** Too few fluorinated compounds ·
formulation-level rather than molecular · wrong material class (bulk fluids,
foreign elements — note polymer *size* is not in this category) ·
structure-insensitive (contact angle) · and the one that was my own error,
**searched at the wrong level of abstraction** — looking for "a textile
endpoint" finds formulation data, looking for "what a formulator computes"
finds a solubility parameter.

## Model coverage as it stands

| model | best target | n fluorinated | floor |
|---|---|---|---|
| logKow | **OPERA LogP** | **1,186** (121 refs) | — |
| logKaw | **Sander Henry's law, measured** | **114** (75 refs) | 0.254 |
| BDE | AtmVOCkin + OPERA AOH external test | 289 + 96 | not yet measured |
| dipole | **Hansen δP** (definitional) · hTTR · PolyOmics dielectric | 63 · 75 · 3,995 | — · 0.041 · — |
| HOMO–LUMO gap | PolyOmics refractive index · AtmVOCkin | 5,730 · 289 | — |
| reduction potential | **perfluoroalkyl halides** | **45** | — |
| oxidation potential | 592-molecule set / OROP | **uncounted** | measurable |
