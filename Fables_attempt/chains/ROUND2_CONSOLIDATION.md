# Round 2 — Consolidation of the six shared-endpoint families

Agent report, 2026-11-25. Fresh spawn after the first attempt was stopped.

---

## 0. OPERATIONAL FINDING THAT INVALIDATES A STANDING ASSUMPTION

**`git clone` over HTTPS to github.com works from the agent sandbox.**

`raw.githubusercontent.com` serves only exact paths and `api.github.com`/`gh` are 403, which
is why **every prior agent in this project concluded GitHub was unreachable for discovery.**
A shallow clone gives the full file tree. This agent cloned polyVERSE (2.7 GB) and counted
its contents directly.

**Any prior "I can't list the repo" finding in this project should be retried as
`git clone --depth 1`.**

**PMC is also not blocked** — the brief's claim that it "has been refused to every agent"
is wrong. This agent read the FluoBase paper from PMC on its first call, then hit
reCAPTCHA interstitials after several more. It rate-limits; it does not refuse.

WebFetch reaches hosts curl cannot: `srd.nist.gov`, `rosap.ntl.bts.gov`,
`fire.tc.faa.gov`, `one.oecd.org`, `arxiv.org`, `nature.com`,
`digitalcollections.ohsu.edu`, `solvay.com`.

Genuinely blocked: `datadryad.org`, `huggingface.co`, `pubs.acs.org`,
`fluobase.siochemdb.com`; and by robots rule rather than proxy,
`kinetics.nist.gov/solution/Search*` and all `github.com/.../tree/...` pages.

`mcp__claude-code-remote__add_repo` was denied by the permission classifier. **The agent did
not need it and did not ask the main session to run it on its behalf** — correct behaviour.

---

## 1. Calibration — a prior agent reproduced exactly

From `Other/Solvent_Diffusivity_Sorption_MTL_NCM/master_solvent_diffusivity_dataset.csv`:
3,044 rows, `Experimental Selector == 1` on 2,421, of which **214 rows are fluorinated
across exactly 12 polymers.** Identical to the prior count.

The `str.replace('*','[*]')` trap does not bite here: polyVERSE uses lettered link atoms
(`[d]`, `[e]`, `[g]`, `[t]`) as well as `[*]`; mapping those to `[*]` before parsing gave
**0 unparseable SMILES** across tables of 154, 46, 294, 58 and 7,826 rows.

---

## 2. F1 — Oxidation rate constant in a hot strong oxidant. SETTLED, UNFAVOURABLY.

**There is no single target: the six categories do not share an oxidant. That is the
family's real problem, not data scarcity.**

| Compilation | Records | Compounds | Refs | Structures? |
|---|---|---|---|---|
| Buxton et al. 1988, *JPCRD* 17:513 (`srd.nist.gov/jpcrdreprint/1.555805.pdf`) | **"over 3,500 reactions"** | not stated | 68 in text | **No** — names, formulas, line formulae, indexes |
| Neta, Huie & Ross 1988, *JPCRD* 17:1027 (`1.555808.pdf`) | Table 3 alone >147 | not stated | 56 | **No** |
| Neta, Huie & Ross 1990, *JPCRD* 19:413 (`1.555854.pdf`) peroxyl | >100 in Tables 3–5 | >100 named | not stated | **No** |
| Liu et al. 2025, *ES&T* 10.1021/acs.est.4c11950 | **2,358 kinetic records** | **1,756 chemicals** | journals + NIST | **Yes — SMILES** |

**The decisive answer: Buxton 1988 — the largest aqueous compilation in existence — covers
only e⁻aq, H•, •OH and •O⁻. Cr(VI), permanganate and persulfate are not in it as
oxidants.** Permanganate appears only as a hydrated-electron reactant in the
activation-energy table; peroxydisulfate only as a competitor reagent. Anodic oxidation is
absent entirely. Neta 1988 does carry **sulfate radical SO₄•⁻ (section 3.12, Table 15)** —
the one real hit on a family oxidant — with persulfate appearing only as its precursor.
Cr(VI) absent; only Cr(II)/Cr(III). Mn only as Mn(II) and Mn porphyrins.

**Permanganate's own literature, opened:** Waldemer 2004 OHSU M.S. thesis
(`digitalcollections.ohsu.edu/record/19/files/19_etd.pdf`) — 4 chlorinated ethylenes + 22
contaminants newly measured, Figure 20 adding literature to ~**50 named entries** (some
grouped as classes — PAHs, PCBs, dioxins — so the compound count is lower still), k″ in
M⁻¹s⁻¹, pH 7 / 25 °C for this work, literature pH 4.6–8.0 and 20–30 °C. **Names only, no
structures, no fluorinated compounds, no Cr(VI) or persulfate data.**

**Fluorinated content across F1's data: close to nothing.** Buxton shows
hexafluoroarsenate(V) and tetrafluoroborate(III) in the hydrated-electron table (OCR too
poor to read values). Neta 1988 has Co(III) complexes with CH₂FCO₂⁻, CHF₂CO₂⁻, CF₃CO₂⁻
ligands. Neta 1990 names fluoromethylperoxyl, trifluoromethylperoxyl and
**perfluoropolyetherperoxyl** radicals. That is the extent. **The acceptance-asymmetry
claim is confirmed from primary sources: there is no fluorosurfactant oxidation kinetics
because fluorosurfactants do not oxidise.**

**Existing model (Rule 7).** Liu et al. 2025: XGBoost; features = MACCS 166 bits + pH + T
(168 total); pKa and α tested and discarded; GCM predictions plus semisupervised
self-training. Split = K-means into **70 chemical clusters** then 8:1:1 — the honest kind —
plus a separate "dissimilar" test at Tanimoto < 0.70. Test R² 0.77, RMSE 0.32, MAE 0.24 log
units. **Test size not stated in compounds** (~236 records by arithmetic from the stated
10%) — the model's one reporting gap. Code at
`github.com/ZhaoLiu0919/hydroxyl-radical-reaction-rate-constant-prediction`. **Cloned: it
contains only `README.md` and two notebooks.** The notebooks read `./Datasets.xlsx` (sheet
`Primary(pH+T)`), `./GCM prediction 2.xlsx`, `./similar test set.xlsx`,
`./DSSTox (100%)_model.csv` — **none of which are in the repo.** Data is in the ACS SI only.
Predictor UI: `envmodel-cwru.streamlit.app`.

**Second incumbent descriptor set (recorded per Rule 0):** Waldemer fitted **E_HOMO, E_gap
(PM5/COSMO), experimental ionization potential, half-wave potential E½, Hammett σ⁻, pKa,
and ozone k″.** Her useful conclusion: **no single descriptor fits all compound classes.**
Ozone k″ was the best cross-class correlate (chlorinated ethylenes R² = 0.86); substituted
phenols reached R² > 0.9 on E_HOMO and E½, 0.86 on σ⁻; **BTEX and oxygenates had no
satisfactory descriptor at all.** Her phenol model mixes phenols and phenolates at pH 7, so
it is pH-locked — a confounding artefact worth flagging.

### The family splits three ways, and soldering is not the only break

- **Mining (Mn(VII)/anodic O₂, hot H₂SO₄, 45–50 °C), Electroplating (Cr(VI), 50–60 °C),
  Metallic/ceramic surfaces, Laboratory supplies:** aqueous, but **two-electron metal-oxo
  oxidants in strong acid.** Cr(VI) and Mn(VII) attack by oxygen-atom or hydride transfer,
  not H-abstraction, **so a kOH model does not transfer** and no compilation covers them.
- **Electroless plating (hypophosphite, pH 4.5–5.5, 85–95 °C) is a REDUCING bath.** The
  endpoint is **miscast for this member**: the candidate's risk there is reduction and
  thermal/hydrolytic stability, not oxidation. **A second genuine break the brief did not
  name.**
- **Soldering, 260 °C air: gas phase, and the break is worse than a phase change.** 260 °C
  air is thermal/oxidative pyrolysis, not solution kinetics; there is no aqueous rate
  constant to predict, and the governing quantity is onset decomposition temperature or an
  Arrhenius thermo-oxidative degradation rate. **Do not force it into this family.**

**Acquisition target, now specific.** The named molecules (CAS 25167-32-2 / 30260-73-2 /
68188-18-1 and the US3489662A benzimidazole sulfonates) are **sulfonated aromatics and
alkyl sulfonates, and that class is in the pulse-radiolysis literature**: alkylbenzene-
sulfonate pulse radiolysis (`doi.org/10.1039/F19797501674`, *JCS Faraday I* 1979, 75:1674),
methanesulfonate/hydroxymethanesulfonate + •OH (`osti.gov/biblio/437073`),
alkylbenzenesulfonate radical cations (`osti.gov/biblio/5973151`). **So kOH for the class is
obtainable compound-by-compound. What does not exist anywhere is Cr(VI) or Mn(VII) kinetics
for them.** The acquisition splits: kOH by literature retrieval, metal-oxo by measurement.

---

## 3. F2 — Cured-film surface free energy. PREMISE WRONG, as anticipated.

**Honest verdict: cured-film surface free energy is not a property of a structure.** Three
independent VERIFIED lines:

**1. The only ML model of this quantity feeds the measurement in as a feature.** Sena,
Johannissen, Blaker & Hay, *J. Phys. Chem. B* 2025, 129:2739 (PMC11912489). **26 polymers**
(23 homopolymers + 3 copolymers; **the paper's own counts are internally inconsistent** —
Methods says 19 procured samples, Fig. 3 says "23 polymers and 3 copolymers"). Features:
**experimental surface energy γ and experimental surface roughness**, plus MD solvation free
energy and 11 RDKit descriptors. Model 1 (with measured γ and roughness) RMSE 5.7°,
R² 0.86; Model 2 (computed only) RMSE 6.5°, R² 0.82. XGBoost, **LOOCV used for both tuning
and evaluation, no held-out test set** — a textbook Rule 7 artefact on 26 points.
**5 fluorinated by count (FEP, PTFE, PVF, PVDF, PCTFE); the authors label only PTFE and PVF
as such.** Output is **water contact angle, not mJ/m²**; γ values are in Table S1, behind
ACS. **Crystallinity and orientation are not discussed at all**; scatter appears only as
literature ranges (PSU 79 ± 6°) and is neither modelled nor propagated.

**2. The experimental literature attributes the low values to orientation, not
composition.** The Kobe thesis (`da.lib.kobe-u.ac.jp/da/kernel/90009377/90009377.pdf`)
measures **P(SF₅) 15.0, P(CF₃) 22.4, P(CH₃) 24.7, P(H) 29.3 mJ/m²** by Fowkes/Owens–Wendt
from dynamic water and ethylene-glycol contact angles, and attributes perfluoroalkyl
polymethacrylates' sub-10 mJ/m² values to the **volume fraction of Rf groups *and their
self-assembly and alignment at the surface***, driven by side-chain rigidity.

**3. Every large structure-keyed polymer dataset excludes it.** PolyBench26 (arXiv
2609.27036, LLNL + FAIR; 17,003 homopolymer and 232,959 copolymer datapoints, 9,905 unique
homopolymer PSMILES, 80,099 copolymers) covers Tg, EA, IP, refractive index, density, Cp,
Cv, Rg — and **explicitly not surface energy, surface tension, contact angle, water vapour
permeability or heat of combustion.** PolyOmics (arXiv 2511.11626, RadonPy; ~130k polymers,
7.3M entries) has no surface tension either. polyVERSE: every CSV header and README grepped
for *surface*, *tension*, *contact angle*, *combustion*, *silane* — **zero hits.**

**So the largest open dataset of this quantity keyed to structure is ~26 polymers,
5 fluorinated, and its γ column is paywalled.**

**Named molecular proxy, and it exists at scale: cohesive energy density / Hildebrand–Hansen
solubility parameter** (γ ∝ CED^(2/3)·V^(1/3) in the Hildebrand–Scott and Wu treatments),
with the film's measured value then set by packing density, side-chain orientation and
roughness.
- `polyVERSE/Other/Cohesive_energy_density/Cohesive_energy_density_2025_06_23.csv`:
  **294 rows, 294 distinct polymers, 43 fluorinated**, median nF 6, median 44 heavy atoms,
  **median F-density 0.158.** Columns `PID, smiles1, value_COE`. MD-derived; **no per-row
  provenance, no method or temperature column.**
- PolyOmics: **CED plus five solubility-parameter terms for 58,834 polymers**, MD-computed,
  **~3,821 PFAS resins claimed in text while Fig. 3e caption says 1,616 — the paper
  contradicts itself; flag before use.** On Hugging Face, proxy-blocked.

Second proxy worth naming: **Zisman critical surface tension of a well-packed monolayer**,
close to structure-determined, but no dataset exists — only scattered Zisman plots.

**Can the nine (+3) share one model? Not as posed.** They can share a *molecular* model of
CED/solubility parameter — one problem across all twelve. They cannot share a model of the
measured film value: substrate and cure differ per category (sol-gel on porous stone vs.
sintered PTFE cookware vs. oriented monolayer on textile fibre), and **the film term, not
the molecule, dominates.** Soldering's anti-creep film is a further break — an oriented
monolayer at 260 °C, needing a *high-temperature* surface tension, and **no dataset carries
temperature-resolved film surface energy at all.**

---

## 4. F3 — Lubricant vapour pressure at service temperature

**The compilation exists and no prior agent found it: OECD ENV/CBC/MONO(2024)5, Table 1**
(`one.oecd.org/document/ENV/CBC/MONO(2024)5/en/pdf`), "Additional structural characteristics
and physico-chemical properties of multiple commercial PFPEs" — **more than 50 rows** of
named commercial grades (Fomblin, Galden, Demnum, Krytox, Zdol) carrying **boiling point,
water solubility and vapour pressure at 20 °C (mmHg)**, with average molecular weight and
end-group (CF₃, CH₂OH, COOH).

Sample values: Galden HT135, 610 Da, bp 135 °C, 5.8 mmHg · Galden HT230, 1020 Da,
0.03 mmHg · Fomblin Y LVAC 06/6, 1800 Da, 8×10⁻⁷ mmHg · Y LVAC 25/6, 3300 Da, 6×10⁻⁸ ·
Fomblin Z/25C, 10,000 Da, 2×10⁻¹² mmHg. Figure 2 plots vapour pressure against MW for
CF₃-terminated grades.

**Rule 6 verdict: trade names, end-groups and average MW — no CAS, no SMILES, no
structures.** The report states that of **153 PFPEs identified, 134 have CASRNs and only 23
have structures on SciFinder.** It confirms the polydispersity problem explicitly: "most
commercial PFPEs have a fairly broad and asymmetrical molecular-weight distribution,"
**PDI 1.3–2 for CF₃-terminated PFPE-Z, 1.5–1.7 for Zdol**, and PFPEs are "always a mixture
of compounds" under the OECD polymer definition. Footnote E admits some MW values are
number-averaged and for others it is **unknown** whether number- or weight-averaged.
**So: average MW only, never a distribution. That is the answer to the open question, and
it is no, nowhere.**

**Manufacturer data beats the compilation on temperature coverage.** Solvay's Fomblin
vacuum-lube datasheet gives, per grade, average MW, vapour pressure at **both 25 °C and
100 °C**, kinematic viscosity, and a **22-hour evaporation loss in wt%** at 120 or 149 °C —
the actual evaporation-rate endpoint, 8 grades, 1,800–6,600 Da. Again **no structure or
formula**, only "the chain contains only carbon, fluorine and oxygen."

**NASA outgassing database: trade-name table, not a dataset.** VERIFIED from the GSFC user
guide: tenth compilation, ~1964–2017, no record count stated. Fields are material name +
component mixture and ratio, TML %, CVCM %, WVR % (only from mid-1975), cure
time/temp/atmosphere, GSFC test number, application, three-letter manufacturer code;
18 use categories. **No structure, no CAS, no composition. Vapour pressure is not reported
at all.** ASTM E595-77/84/90, fixed 125 °C / 24 h vacuum, collector 25 °C, WVR at 25 °C /
50% RH. **It measures TML/CVCM, which is not the endpoint and cannot be converted to one.**

**Can the three share one model? Two of three.** Music instruments and Watchmaking are both
ambient-to-50 °C thin-film lubricants and share a target. **Laboratory supplies does not** —
it spans vacuum-grease service and bakeout, where Solvay-style **evaporation loss at
120–149 °C** is the operative number. The deeper split is by chemistry: the 360 Antoine
curves serve single molecules; PFPE grades need either a distribution-aware model or
per-grade regression on average MW and end-group — and **OECD Figure 2 shows that regression
is close to one-dimensional in log P vs MW at fixed end-group, which is a cheap and honest
model.**

**Acquisition:** digitise OECD MONO(2024)5 Table 1 (>50 grades) and join to the 23 PFPEs
that have structures.

---

## 5. F4 — Silane hydrolysis and condensation. THE OPTIMISM IS NOT SUPPORTED.

**The smallest family examined.** Best single experimental source is Issa, El-Azazy & Luyt,
*Sci. Rep.* 9:17624 (2019), and Rule 4 guts it:

- **10 silanes** (TEOS, OTES, CTES, PTES, ISBTES, STES, ATES, DMDES, DPDES, TMES).
- Table 2: log(k_spon) for **5** × 3 solvents = 15 values.
- Table 3: log(k_corr) for all **10** × 3 catalysts × 3 solvents = 90 values.
- **~105 records = 10 compounds × 3 solvents × 3–4 catalyst conditions.** Exactly the
  Rule 4 trap shape.
- **No pH values are reported at all** — catalysts given by type and concentration. **The
  brief's "pH- and water-activity-resolved" framing is not met by the primary source.**
  Water fixed at 3.5 M (2 M for CTES).
- Temperature for the main set was **uncontrolled room temperature**; only CTES was run at
  RT/40/60/90 °C.
- **Zero fluorinated silanes.** Fluorine appears only as the NaF catalyst.
- **No dataset released**, no data-availability statement.
- Descriptors the incumbents use: **Taft σ* and E_s, molecular volume, logP, pKa, H-bond α
  and β, dipole moment, vapour-pressure ratio.** Fit quality reported **only** for CTES
  thermodynamic correlations (ΔH‡–ΔS‡ R² 0.943/0.974; Ea–lnA R² 0.944/0.974) — these are
  Cremer–Constable/isokinetic plots, **partly autocorrelated by construction and not
  predictive validation.** For the rate data the authors claim only that "approximate
  prediction is possible" from molar volume, β and logP, with **no R², no cross-validation,
  no external test. Flag as an unvalidated correlation, not a model.**

**Can the three share one model? Yes, trivially, and that is the problem.** Stone/concrete/
tile, Glass and Wood all condense onto surface silanols and share one target. There is no
condition split worth modelling — **there is barely any data.** The route asymmetry is real
(a genuine PFAS-FREE-ROUTE endpoint, no incumbent blind spot), but **the asymmetry buys
nothing when neither side has data.** F4's promise was that the data would be there because
the chemistry is non-fluorinated and well studied. **The chemistry is well studied
mechanistically; it is not tabulated. 10 silanes is not a training set.**

---

## 6. F5 — Net heat of combustion. SOLVED, and the anchor was wrong in two ways.

**A working mirror was found. The FAA data is in hand:**
**`https://www.fire.tc.faa.gov/pdf/chemlab/hoc.pdf`** — Walters, Hackett & Lyon, *Heats of
Combustion of High Temperature Polymers*, FAA William J. Hughes Technical Center AAR-422,
c. 2000–01. (The two URLs the main session tried, `fire.tc.faa.gov/pdf/97-8.pdf` and the
DTIC mirror, remain dead; **this is a different path on the same host and it serves.**)
Second mirror: `rosap.ntl.bts.gov/view/dot/16407/dot_16407_DS1.pdf` is *Polymer
Flammability*, DOT/FAA/AR-05/14 (Lyon & Janssens 2005) — 21 polymers with **effective** HOC
from fire calorimetry, none fluorinated, not the compilation.

### Two corrections (Rule 8)

**1. It is 49 records, not 47.** The table runs 1–49; E (Δh_c/r_o) is derived for 48.
Rule 4: six entries are duplicate grades of the same polymer (PMMA ×2, PPS ×2, PEEK ×2,
PC ×2, PEI ×2, polysulfone ×2), so **49 records ≈ 43 distinct polymers.** The fluorinated
count of 3 is right, and **all three can now be named**: **PTFE (#2)**,
**hexafluorobisphenol-A cyanate ester (#29, Q_c 18.71 / Δh_c 18.25 / E 12.23)**, and
**6F-ETPP (#44, hexafluorobisphenol-A aryl ether with triphenylphosphine oxide, 26.50 /
25.74 / 13.35)**.

**2. The headline ratio mixes gross against net.** The table gives three columns: **Q_c
gross (bomb), Δh_c net, and E per gram of O₂.** PE is **Q_c 47.74, Δh_c 44.60.** PTFE is
6.68 for both (it forms no water). So **"6.68 against 47.74" is net-vs-gross and gives
7.15×; the correct net-vs-net figure is 6.68×.** The per-g-O₂ ratio of **1.246× (13.01 /
10.44) is confirmed exactly.** **The denominator-chooses-the-winner point survives intact —
6.7× becomes 1.25× — and only the first number needs restating.**

**Group contribution: already fitted, and the FAA set is already its validation set.**
Walters/Lyon do not fit their own scheme; they **apply tabulated Van Krevelen and Benson
group contributions to heats of formation and compare against bomb calorimetry for 38 of
their polymers.** So the anchoring asked about **has been done once, for 38 polymers, by the
same paper.** The modern extension is Naef, *Molecules* 2021, 26:6101 (PMC8539152) —
unopened (PMC reCAPTCHA; mdpi.com client error), counts **UNCERTAIN**. Largest small-molecule
compilation: Gharagheizi et al., at
`acs.figshare.com/articles/dataset/.../2016117` (blocked). PolyBench26, PolyOmics and
polyVERSE all exclude heat of combustion.

**Can the two share one model? Yes for the molecular part, no for the decision.** Flame
retardants and Aerospace oxygen service share per-repeat-unit thermochemistry and can share
one regression. They **must not share a denominator**: flame retardancy is governed by heat
release per unit mass of fuel, oxygen service by heat release per unit oxygen consumed, and
the FAA numbers show those orderings **disagree by a factor of 5. Report both columns or the
model will recommend PTFE into an oxygen system where it is barely better than
polyethylene.**

---

## 7. F6 — Film water-vapour permeability. THE BRIEF'S CENTRAL CLAIM IS WRONG.

**The brief said: "Water specifically is the gap — polyVERSE's solvent sorption table
contains zero water rows."** The second clause is true and was verified:
`master_uptake_sorption_dataset.csv` (2,277 rows, 46 polymers, 8 fluorinated) and
`master_solvent_diffusivity_dataset.csv` (3,044 rows, 154 polymers, 31 fluorinated) have
**91 and 176 distinct solvents respectively and not one water row.**

**But the conclusion is wrong. The water rows are in a different polyVERSE folder — the gas
transport table, not the solvent table.**

`polyVERSE/Other/Gas_permeability_solubility_diffusivity/master_transport_2025_08_13.csv` —
**7,826 rows, 9 columns** (`property, smiles_string, p_csmiles, value, unscaled_value,
Activity, Temp, Solvent_SMILES, source`). **The `property` field encodes provenance in its
own name:** p/d/s × exp/sim × gas. **H₂O is one of the gases.**

| property | rows | distinct polymers |
|---|---|---|
| `d_exp_H2O` | **90** | 45 |
| `p_exp_H2O` | **36** | 27 |
| `s_exp_H2O` | **34** | 25 |
| `s_sim_H2O` | 45 | 45 |
| **total H₂O** | **205** (160 experimental) | **56 distinct polymers** |

**Fluorinated: 5 of 56 polymers, all nF = 6, all 6F-bisphenol-A polyimides**, heavy-atom
counts 37–60, F-density 0.100–0.162. **Zero unparseable SMILES.** Per-row Activity
(0.0–0.98, 20+ distinct values) and Temp (15 distinct values, 278–338 K). Units from the
README: permeability (cc·cm)/(cm²·s·cmHg), solubility cc/(cc·cmHg), diffusivity cm²/s;
`value` is log₁₀, `unscaled_value` raw. Sources: `Gas npj paper (2024)` 4,812 rows,
`Gas npj (2024)+polyBERT` 1,959, `polyVERSE_2025_06_23` 984, `polyBERT` 57, mixed 14.

**Rule 1 on this file: provenance is per row but coarse.** exp-vs-sim is reliable (it is in
the property name) and `source` is per row. But there is **no per-row literature reference,
no method field, and no DOI** — so a row cannot be traced to its measurement, and
plot-digitisation or fit-output traps **cannot be ruled out by inspecting this file alone.
Treat the 160 experimental water rows as needing provenance work, not as clean.**

**Cross-check that validates the file.** The Ramprasad packaging paper (arXiv 2511.04704)
reports water-vapour-permeability training data as **39 points / 27 polymers.** This agent
counts **36 rows / 27 polymers** in `p_exp_H2O`. **The 27 polymers match exactly; the row
count differs by 3** — the paper's 39 may include 3 points dropped in the 2025
reconsolidation.

**Rule 7 on the two relevant models.**
- Zhu, Kim, Chandrasekaran, Everett, Ramprasad & Lively, *J. Polym. Eng.* 2020
  (10.1515/polyeng-2019-0329): **1,501 permeability measurements / 315 polymers**, CH₄ 258,
  CO₂ 293, H₂ 174, He 183, N₂ 293, O₂ 300 — **water is not among them.** GPR/RBF on a
  299-component hierarchical fingerprint with one-hot gas identity. Test = 31 polymers /
  150 points; train R² 0.99, test R² 0.93. **R² only, no RMSE** — and per-gas R² of
  0.98–0.99 against a pooled test R² of 0.93 is worth a second look. Data not released.
- arXiv 2511.04704 (packaging): water vapour permeability one of 8 properties, **39 points /
  27 polymers**, units cm³STP·cm/(cm²·s·cmHg), **stratified split on the polymer SMILES
  string** (good), deep learning plus multi-task. Fluorinated count not reported. Only the
  virtual library is released, not training data or code.

**Cup-method RP% is a different quantity and does not join.** UNI-EN 15803 RP% is a
relative-permeability ratio on a stone or paper substrate, dimensionless and
substrate-referenced; the polyVERSE rows are intrinsic film permeability coefficients. **The
conservation acceptance numbers (RP% > 80, fluorinated oligoadipamide 89–90, ΔE ≤ 3) cannot
be predicted from a model trained on the 205 rows** without a substrate-specific calibration
that does not exist. **Treat RP% as an acceptance gate in different units, not the
modelling target.**

**Can the five share one model? Three can, two cannot.** Stone, Wood and Books/paper
conservation all use cup-method RP% on a porous inorganic or cellulosic substrate and share
both target and gate. **Leather and Apparel use intrinsic film WVTR with a textile
hand/comfort criterion, and Apparel's target is a HIGH permeability (breathability) while
Stone's is a non-reduction constraint — opposite directions on the same axis.** The
intrinsic-permeability model is one model for all five; the acceptance criterion is not.

---

## 8. Verdicts

**Most buildable today: F6**, on a corrected basis. The only family with a machine-readable,
structure-keyed, experimentally flagged table of the actual target quantity, opened and
counted — 160 experimental water rows, 56 polymers, 5 fluorinated, per-row activity and
temperature, zero parse failures, and an independent 27-polymer cross-check against a
published count. 56 polymers is small but **Rule 2 forbids demoting it for that**, and it
sits inside a 7,826-row multi-gas table that makes **multi-task transfer from O₂/CO₂/N₂
(620–758 polymers each) the obvious architecture.**

**F5 is a close second and arguably more finishable:** 43 polymers is smaller, but the
target is near-additive, a group-contribution scheme is **already validated on 38 of them**,
and small-molecule combustion data is abundant.

**Best acquisition target: F4.** The cleanest shape of any family — one well-defined target,
three categories that genuinely share it, a PFAS-free route so no incumbent blind spot, and
an existing total of roughly **10 compounds.** A campaign of 50–100 commercial
organofunctional alkoxysilanes at controlled pH and water activity takes the family from
unmodellable to modellable, and **nothing else converts so much value per measurement.**

**F1 is the higher-value family but the worse acquisition target**, because its missing data
is not one measurement type but **four unrelated oxidant chemistries**, and two of its six
members (electroless plating, soldering) need a different endpoint entirely.

**F2: the quantity is not a property of a structure.** Molecular proxy: **cohesive energy
density / Hildebrand–Hansen solubility parameter**, 294 polymers (43 fluorinated, F-density
0.158) in polyVERSE and 58,834 in PolyOmics; secondarily **Zisman critical surface
tension.** Model the proxy and treat packing density, side-chain orientation and roughness
as a per-category film term fitted from a handful of measurements. **The same verdict shape
as the crystallinity agent's: the molecular part is real, the specimen part is not.**

## Contradictions of the brief (Rule 8)

1. **PMC is not blocked** — FluoBase and three other papers read from it. It rate-limits to
   reCAPTCHA after several calls.
2. **GitHub is reachable by `git clone`**, though not by API, raw-listing or robots-blocked
   tree pages. **This invalidates the project's standing assumption about GitHub.**
3. **F6's water gap does not exist.** 205 H₂O rows, 160 experimental, 56 polymers, in
   polyVERSE's gas-transport folder. "Zero water rows" is true only of the solvent-sorption
   file that was checked.
4. **F5's FAA set is 49 records / ~43 distinct polymers, not 47**, and the 6.68-vs-47.74
   comparison **mixes net against gross**; net-vs-net is 6.68×, not 7.15×.
5. **F5's FAA report is fetchable** at `fire.tc.faa.gov/pdf/chemlab/hoc.pdf`.
6. **A group-contribution scheme has already been anchored on the FAA set** — Van Krevelen
   and Benson, 38 polymers, in the same paper.
7. **F4's primary source reports no pH at all**, so the pH-resolved rate constants the brief
   asked for do not exist even in the best source.
8. **F2's 6–13 mJ/m² anchor is for highly oriented long-chain films only.** The nearest
   primary measurements give **P(CF₃) 22.4 mJ/m²**, and perfluoroalkyl polymethacrylates are
   described as "lower than 10," not 6–13.
9. **FluoBase carries nothing for F5 or F3**, and the paper gives **no per-property value
   counts** for BDE, redox potential or Mayr parameters.
10. **The polyVERSE solvent-diffusivity count (214 rows / 12 polymers) is exactly right** —
    recorded because it calibrates the prior agent as reliable.

---

## 9. Could not reach — exact URLs and the query to run

**FluoBase, report-only.** From PMC11816768 (DOI 10.1186/s13321-025-00949-x), VERIFIED by
reading it: 2,050 molecules (1,810 fluorinated reagents + 240 fluorinated functional
molecules), 7,373 property records, 747 3D structures, 200 CCDC crystal entries, 1,208
references. Reagent fields: appearance, density, bp, mp, refractive index, solubility,
stability, **Mayr electrophilicity/nucleophilicity, homolytic and heterolytic BDE.**
Filterable on crystal info, 3D structure, homolytic BDE, heterolytic BDE, redox potential.
Identifiers: name, formula, InChI, InChIKey, canonical SMILES, CAS (functional molecules
only). REST API is mainly image-from-SMILES; GraphQL for data. No bulk download.
"Non-profit academic purposes only." **It has no surface tension, no heat of combustion and
no vapour pressure, so it is of no use to F2, F3, F5 or F6. The paper gives no per-property
counts**, so how many of the 7,373 records are BDE or redox is unknown and must be read off
the site.
→ Main session: register at `https://fluobase.siochemdb.com`, then run a GraphQL query
returning per compound `canonical SMILES, CAS, homolytic BDE, heterolytic BDE, redox
potential, Mayr E, Mayr N` with the record count per field, filtered on each of the five
filter flags in turn.

**NDRL/NIST SRD 40.** `kinetics.nist.gov/solution/Search*` is **robots-disallowed** to
WebFetch and curl-refused. Catalog entry: HTML only, no downloadable files, NIST open
licence, last updated 2002-01-01, DOI 10.18434/T41S3Q, contact chris.muzny@nist.gov;
**no record, compound or reference counts published anywhere reachable.**
→ Suggested main-session queries, as **reactant 1**: `Cr`, `CrO4-2`, `Cr2O7-2`, `MnO4-`,
`S2O8-2`, `SO4-` — the decisive test of whether the family's oxidants are in SRD 40 at all.
Then as **reactant 2** against `OH`: `25167-32-2`, `30260-73-2`, `68188-18-1`, plus the
names `benzenesulfonate`, `dodecylbenzenesulfonate`, `methanesulfonate`,
`secondary alkanesulfonate`.
**[MAIN SESSION NOTE: these queries were run before this report arrived. The SRD 40 backend
is DOWN — every query returns "Unable to connect to database. Cannot get a connection, pool
error" and a Java null-pointer in executeQuery. So the interface cannot settle the question
for anyone. But this agent read the underlying JPCRD compilations directly and found that
Cr(VI), permanganate and persulfate are absent as oxidants, which settles it from the
source instead. The two findings agree and the question is closed.]**

**Notre Dame JPCRD PDFs — no longer needed from box.com.** All three are on NIST's own
server and WebFetch reads them: hydrated electron/H/•OH `https://srd.nist.gov/jpcrdreprint/1.555805.pdf`
· peroxyl radicals `.../1.555854.pdf` · **inorganic radicals (the SO₄•⁻ one, which the brief
did not list) `.../1.555808.pdf`.** One-electron reduction potentials 1989 is probably
`.../1.555739.pdf` or `.../1.555978.pdf` — unopened; try both if F1 needs it.

**Proxy-blocked, exact file URLs:**
- F1 training data — ACS SI for the 2,358-record / 1,756-compound kOH set. The repo's
  notebooks name the files: `Datasets.xlsx` (sheet `Primary(pH+T)`), `GCM prediction 2.xlsx`,
  `similar test set.xlsx` (sheets `test_set`, `remaining_set`), `DSSTox (100%)_model.csv`.
  Start at `https://pubs.acs.org/doi/10.1021/acs.est.4c11950` → Supporting Information.
- F2 γ values in mJ/m² for the 26 polymers —
  `https://pubs.acs.org/doi/suppl/10.1021/acs.jpcb.4c06608/suppl_file/jp4c06608_si_001.pdf`,
  **Table S1**; repeat-unit structures in **Figure S1** of the same file.
- F2 proxy at scale — `https://huggingface.co/datasets/yhayashi1986/PolyOmics` (and
  `https://huggingface.co/api/datasets/yhayashi1986/PolyOmics`). Pull CED and the five
  solubility-parameter columns for 58,834 polymers, and **resolve the 3,821-vs-1,616 PFAS
  contradiction.**
- F6 secondary — `https://datadryad.org/downloads/file_stream/2962024` (`Perm_Data-1.csv`,
  1.12 MB), `.../2962023` (`Perm_Data_refs-1.csv`), `.../2962028` (`README.md`).
  ~500 polymers; **check whether H₂O is among its gases.**
- F5 largest small-molecule compilation —
  `https://acs.figshare.com/articles/dataset/Prediction_of_Standard_Enthalpy_of_Combustion_of_Pure_Compounds_Using_a_Very_Accurate_Group_Contribution_Based_Method/2016117`.

**Reachable but reCAPTCHA'd after repeated calls — retry, not blocked:**
- **F4's one chance at a larger compound count:** `https://pmc.ncbi.nlm.nih.gov/articles/PMC6473841`
  — *Polymers* 2019, 11:537, "Kinetics of Alkoxysilanes and Organoalkoxysilanes
  Polymerization: A Review," **Table 1** (`.../table/polymers-11-00537-t001`). Need: how
  many distinct silanes carry rate constants, with pH, water:silane ratio, solvent,
  temperature, reference count, and whether any fluoroalkylsilanes appear.
- F5 modern group-additivity: `https://pmc.ncbi.nlm.nih.gov/articles/PMC8539152/` — Naef,
  *Molecules* 2021, 26:6101. Need training-set size, halogen/fluorine subset, parameter
  count, cross-validation type and error, release status.
- F5 alternative: `https://pmc.ncbi.nlm.nih.gov/articles/PMC12444530`.

**Robots-disallowed to WebFetch (not proxy-blocked):** all `github.com/<owner>/<repo>/tree/...`
pages. **Irrelevant now — use `git clone --depth 1`.**
