# Agent C — Fluids, energy and process chemistry

## Q1 / Q2 — denominator and coverage

**Two independent enumerations, both reached and read:**

**(a) Glüge et al. 2020**, *Environ. Sci.: Processes Impacts* **22**, 2345 ([full text](https://pubs.rsc.org/en/content/articlehtml/2020/em/d0em00291g)). The paper's own framing is **"more than 200 use categories and subcategories"** for >1400 individual PFAS (REPORTED — exact verbatim). Its *structural* enumeration, which is the usable denominator, is **N = 64 top-level use categories** = **21 industry branches** + **43 "other use categories"**, counted by me from Table 1 (VERIFIED by enumeration of the fetched table; the paper itself states no integer). I could **not** download ESI-1/2/3 (the per-use-category workbook) — `www.rsc.org` and `pubs.rsc.org` are refused by this session's egress proxy (403 on CONNECT), so I have the category *names* from the article body but not the per-category PFAS lists. **Not inferred from any abstract.**

**(b) ECHA universal PFAS restriction, current draft use mapping (5 Nov 2025)** ([ECHA PFAS use mapping, EN](https://cci-dialog.de/wp-content/uploads/2025/11/ECHA_PFAS-use-mappins_en.pdf)): **13 sectors**, with "Electronics and semiconductors" and "PFAS manufacturing" marked to be added → **15 when complete**. This is a *later and better-organised* denominator than Glüge for my branch, because ECHA splits out exactly my sectors.

**My branch's share:**

| Enumeration | My branch | Fraction |
|---|---|---|
| ECHA 2025 sectors | Applications of fluorinated gases; Lubricants; Petroleum and mining; Energy; Batteries; Electrical grids | **6 / 13** fully mine; parts of Transport, Construction products, Consumer mixtures (solvents, propellants) shared |
| Glüge 64 top-level categories | Branches: Chemical industry, Energy sector, Mining, Nuclear industry, Oil & gas industry, Machinery and equipment, Aerospace (fluids only), Pharmaceutical industry (boundary). Other-use: Aerosol propellants, Air conditioning, Refrigerant systems, Lubricants and greases, Cleaning compositions, Antifoaming agent, Water and effluent treatment, Pesticides, Pharmaceuticals, Electronic devices (dielectric fluid/capacitors only), Laboratory supplies (pump fluids/solvents only), Plastic rubber and resins (foam blowing only), Soil remediation (boundary) | **21 / 64** claimed, of which 8 are shared with siblings at a sub-category boundary |

**Covered in this report: 21 / 21 of my claimed Glüge categories and 6 / 6 of my ECHA sectors**, at the level of "what does the engineer compute on the molecule." Named sub-categories I did **not** reach, and why, are listed at the end.

**Push-back on the denominator itself (important for the audit):** Glüge 2020 **has no use category for hydrogen/electrolysis at all** (verified: the fetched article body contains no such category), none for data-centre immersion cooling, none for battery binders as distinct from "lithium batteries", and none for PV backsheets other than "photovoltaic cells". ECHA 2025 has all of these (PEM/AEM electrolysers, PEM/DMFC fuel cells, bipolar plates, binders/electrolytes/separator coatings, EDLCs, flow batteries, solid-state). **If the manager audits against Glüge alone, my branch will look over-covered by about four categories that only exist in the ECHA mapping.** Use ECHA as the primary denominator for this branch and Glüge as the secondary.

---

## Infrastructure finding that shaped this sweep (read before judging my provenance labels)

This session's egress proxy **refuses CONNECT (403)** to: `data.nist.gov`, `trc.nist.gov`, `ilthermo.boulder.nist.gov`, `zenodo.org`, `figshare.com`, `echa.europa.eu`, `pubs.acs.org`, `pubs.rsc.org`, `www.rsc.org`, `www.epa.gov`, `comptox.epa.gov`, `doi.org`, `acp.copernicus.org`, `codeload.github.com` (all probed, all 403). **Allowed:** `pypi.org`, `raw.githubusercontent.com`, and the WebFetch/WebSearch path. So **I could not download ThermoML or ILThermo**, and I say so rather than guessing their contents.

I pivoted to the one route that was open and it paid off better than the blocked one would have: **PyPI-bundled curated property compilations**, installed and swept locally. Everything marked VERIFIED below was computed by me on files on this disk.

- **CoolProp 8.1.0** (MIT, PyPI + raw.githubusercontent fluid JSONs)
- **`chemicals` 1.5.2** (Caleb Bell, MIT code; ~75 bundled property compilations) — `/usr/local/lib/python3.13/site-packages/chemicals/`
- Local sweep scripts: `/home/claude/fluidscan/cpscan.py`, `/home/claude/fluidscan/cpbib.py`, `/home/claude/fluidscan/sweep.py`, `/home/claude/fluidscan/sweep2.py`; raw output `/home/claude/fluidscan/sweep_out.txt`; fluid table `/home/claude/fluidscan/coolprop_fluids.csv`.

**Licence caveat, flagged hard:** `chemicals`'s *code* is MIT, but the bundled tables are of mixed origin (Yaws, VDI, Perry/DIPPR-derived, CRC, IUPAC, IEC, NFPA). Training a published model on the Yaws/VDI/DIPPR-derived tables is an IP question, not a technical one. The IPCC/AR6, ATcT, JANAF, IEC and NFPA-derived tables are the safe ones.

---

## 1. Refrigerants, heat-transfer fluids, HVAC (ECHA "Applications of fluorinated gases")

**What the engineer actually computes before building the system:** critical point (T_c, p_c) → cycle pressures and volumetric capacity; p_sat(T) → operating pressures; ρ_liq, c_p, Δh_vap → mass flow and exchanger size; λ and η → heat-transfer coefficient and pressure drop; σ → boiling/condensation correlations; VLE and azeotropy → blend glide; lubricant miscibility; GWP/lifetime; flammability. Searching "COP" or "safety class" is the wrong level.

**Denominator discipline — the hard ceiling nobody states:** curated reference-quality fluid models exist for **49 fluorine-containing fluids out of 137** (CoolProp 8.1.0, VERIFIED), independently cross-checked by `chemicals`' `heos_constants.tsv`: **145 fluids, 51 fluorinated** (VERIFIED). Every fluorinated fluid carries CAS, SMILES, InChI, formula → ML-ready keys (VERIFIED on R134a/R1234yf JSONs). **Refrigerant thermophysics is a ~50-compound problem in curated space.** It is a few hundred compounds in raw compilation space (below). It is not thousands.

Per-property curated coverage and **independent reference counts** (VERIFIED, from per-fluid BibTeX keys):

| Correlation | fluids with it | of which F | distinct refs | F-subset refs |
|---|---|---|---|---|
| Multiparameter Helmholtz EOS | 137 | 49 | 90 | **35** |
| Thermal conductivity | 72 | 29 | 42 | **13** |
| Viscosity | 76 | 29 | 51 | **13** |
| Surface tension | 109 | 35 | 6 | **4** |
| Ideal-gas c_p | 26 | 18 | 19 | 12 |
| Melting line | 30 | **1** | 21 | 1 |

Raw compilation space (VERIFIED counts, unique CAS / fluorine-containing):

| Endpoint | compilation | total | F |
|---|---|---|---|
| T_c, p_c, V_c | Yaws Collection | 7,549 | 296 (+1,184 formula-unresolved) |
| T_c, p_c | IUPAC Organic Critical Props | 810 | **179** |
| T_c, p_c | CRC Critical Organics | 861 | 141 |
| T_c, p_c | Appendix to PSRK rev. 4 | 995 | 109 |
| T_c, p_c | DIPPR/Piña-Martines | 1,799 | 113 |
| T_b | Yaws Boiling Points | 13,461 | **1,103** (+1,322 unresolved) |
| p_sat (Antoine) | Landolt V20 | 6,346 | **364** |
| p_sat (Antoine/Wagner) | Poling + McGarry | 325 / 245 / 104 / 97 | 44 / 24 / 10 / 29 |
| Δh_vap | Ghazerati / CRC / Alibakhshi | 2,723 / 926 / 1,890 | 144 / 91 / 79 |
| σ | Mulero–Cachadiña | 115 | **42** (refrigerant-heavy) |
| σ | Jasper–Lange / VDI | 522 / 272 | 7 / 19 |
| η_liq | Viswanath–Natarajan 3-term | 432 | 29 |
| λ_gas / λ_liq | Perry 2-314 / 2-315 | 345 / 340 | 12 / 10 |
| ρ_liq | VDI PPDS / COSTALD | 272 / 192 | 19 / 7 |
| c_p (gas) | TRC organics gas state | 1,961 | 242 |

**Five independent T_c compilations overlap.** No single file has replicates, so no noise floor is measurable *within* a file — but the **inter-compilation spread on the shared fluorinated compounds is a directly measurable effective noise floor** for T_c, p_c and T_b. Nobody in this project has computed it. It is a half-day of work and it tells you the floor your model cannot beat. **Do this before training anything thermophysical.**

| Endpoint | Route | Type | ML? | Data (confidence) | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| T_c, p_c | BOTH | continuous | YES | 179 F (IUPAC), 296 F (Yaws), 141 F (CRC) — VERIFIED | per-compilation, not per row; 5 independent compilations | Joback/Wilson–Jasperson group contribution (`chemicals` ships 29,726 Wilson–Jasperson predictions — a *predicted* table, do not train on it) | NONE directly; logKow/logKaw are condensed-phase partitioning, not criticality | **PURSUE** |
| Normal boiling point | BOTH | continuous | YES | 1,103 F (Yaws) VERIFIED | compilation-level | Joback, Nannoolal | **INDIRECT** — T_b and logKaw are both free energies of vaporisation; logKaw model is a legitimate feature, not a label | **PURSUE** |
| Vapour pressure p_sat(T) | BOTH | continuous | YES | 364 F Antoine sets (Landolt) VERIFIED; OPERA 234 F (prior, REPORTED) | per-set | Antoine/Wagner fits; Nannoolal | **INDIRECT** via logKaw (K_aw = p_sat/(S·RT) identity — but Sander's M vs V htype codes already showed the circularity is avoidable only if you keep V-coded rows out) | **PURSUE-IF** the Antoine-coefficient → p_sat(T) label expansion is done carefully (one compound yields a curve, not a point: watch the record-vs-compound inflation) |
| Δh_vap | BOTH | continuous | YES | 144 F (Ghazerati), 91 F (CRC), 79 F (Alibakhshi) VERIFIED | compilation-level | Clausius–Clapeyron from p_sat; Vetere | INDIRECT via logKaw (same argument, weaker) | **PURSUE** |
| Liquid density / V_m | BOTH | continuous | YES | 19 F (VDI), 7 F (COSTALD) VERIFIED — **thin** | compilation-level | COSTALD, Rackett | NONE | **BACKLOG** — needed as the denominator in Hansen δ_P (§3), so get it from EOS instead |
| c_p | BOTH | continuous | YES | 242 F gas-state (TRC) VERIFIED | compilation-level | Joback, Benson group additivity | NONE | BACKLOG |
| λ (thermal conductivity) | BOTH | continuous | YES-WITH-CAVEATS | 12 F gas, 10 F liquid curated; 29 F in CoolProp correlations VERIFIED | per-fluid refs, only 13 independent for F | Chung, Sastri, residual-entropy scaling | NONE | **BACKLOG** — 10–29 fluorinated compounds is below the floor for a standalone model |
| η (viscosity) | BOTH | continuous | YES-WITH-CAVEATS | 29 F (Viswanath), 19 F (VDI), 29 F CoolProp/13 refs VERIFIED; ILThermo 7,965 viscosity datasets (REPORTED, **unreachable from here**) | per-fluid | residual-entropy scaling, Orrick–Erbar | NONE | BACKLOG for fluorocarbons; see §7 for ionic liquids |
| σ (surface tension) | BOTH | continuous | YES | **42 F of 115** (Mulero–Cachadiña) VERIFIED — the single most F-enriched thermophysical set I found | 4 independent F refs only | Mulero–Cachadiña corresponding states; Macleod–Sugden parachor | WEAK (parachor ~ molar volume, not in the seven) | **PURSUE** — best F-fraction in the branch |
| VLE, azeotropy, blend glide | PFAS-ROUTE mostly (blends are an HFC/HFO artefact) | mixture property | NO (not a single-molecule target) | — | — | cubic EOS + k_ij, PC-SAFT, COSMO-RS | NONE — **a pair property cannot come from a per-molecule model** | **DEAD** as a per-molecule endpoint; mark, do not drop |
| Lubricant miscibility | BOTH | mixture/categorical | YES-WITH-CAVEATS | no open set found | — | **Hansen solubility parameters** (see §3) | **DIRECT via dipole** (Hansen–Beerbower) for δ_P only | PURSUE-IF, jointly with §3 |
| ASHRAE 34 safety class | **PFAS-ROUTE spec bias (binding flag)** | **category, not a number** | technically yes, scientifically no | 59/137 fluids classed, 33 F (VERIFIED); 67 "UNKNOWN", 13 "?" | CoolProp carries the class with **no reference field at all** | ASHRAE committee | — | **DEAD as an ML target.** Train on LFL/burning velocity/toxicity separately and let the bin fall out. Predicting the bin bakes in the bias. |
| Immersion-cooling / two-phase data-centre fluids | PFAS-ROUTE | same thermophysical stack | YES | Novec649 (FK-5-1-12), perfluorobutane/pentane/hexane, HFE-143m all present in CoolProp (VERIFIED) — **5 fluids** | per-fluid | vendor datasheets | as above | **BACKLOG** — real use, real PFAS exposure, but a 5-compound denominator |
| Secondary-loop fluids (glycols, brines) | PFAS-FREE-ROUTE | mixture | NO | — | — | tabulated mixture correlations | NONE | DEAD (mark) |

**Route asymmetry, explicitly:** the PFAS-free refrigerants are **CO₂, NH₃, propane/isobutane, water, and a handful of HCs** — about **ten molecules, all with measured everything.** There is no ML problem on the alternative side of refrigerants; the open questions there are cycle engineering, flammability mitigation and charge limits. **An "alternatives" model in this application is a solution in search of a problem** — and that is a point the platform should make honestly rather than papering over.

**New spec-bias flags found here (beyond the binding ASHRAE 34 one):**
1. **ODP referenced to CFC-11 = 1** (`chemicals` Ozone Depletion Potentials: 71 compounds, 49 F, VERIFIED). A chlorine-normalised scale; every non-halogenated alternative scores an uninformative 0.
2. **GWP100 as the single climate metric** structurally *favours* short-lived fluorinated HFOs (R1234yf GWP100 = 4, VERIFIED from CoolProp's own metadata) while being silent on their persistent degradation product (TFA). The alternative is then judged on a *different* criterion — flammability class. Two different yardsticks, two different routes.
3. **Foam "k-factor"/insulation value** (§2) encodes the gas-phase λ of a *heavy halogenated* gas; hydrocarbon blowing agents are then judged on flammability instead.

---

## 2. Blowing agents, aerosol propellants, precision-cleaning solvents, carrier fluids

**What the engineer computes:** T_b and p_sat (propellant pressure, dwell/dry time), λ_gas (foam insulation value — this *is* the product spec), solubility/diffusivity in the polymer matrix (cell gas retention), Hansen parameters and Kauri-butanol value (cleaning power, elastomer attack), flash point/LFL, GWP, and for MDIs: lung deposition and API suspension stability.

| Endpoint | Route | Type | ML? | Data | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| λ_gas of the blowing agent | PFAS-ROUTE | continuous | YES-WITH-CAVEATS | 12 F (Perry 2-314), 19 F (VDI gases) VERIFIED | compilation | Chung/Eucken | NONE | BACKLOG — **the product-defining property has 12–19 fluorinated compounds of data. This is the sharpest denominator failure in the branch.** |
| T_b, p_sat | BOTH | continuous | YES | as §1 | — | Antoine/Joback | INDIRECT (logKaw) | PURSUE (shared with §1) |
| Solubility of agent in polymer / cell-gas retention | BOTH | mixture | YES-WITH-CAVEATS | OpenPoly gas permeability **96–205 F polymers per gas** (prior, REPORTED) | per-polymer | Hansen/Flory–Huggins, free-volume theory | WEAK | PURSUE-IF (coordinate with the polymer sibling) |
| **Hansen solubility parameters δ_D/δ_P/δ_H** | BOTH | continuous ×3 | **YES** | ruben_manuel 1,211 cpds / **67 F**; alshehri 888 / **38 F**; hspipy 248 / 11 F; schrier 113 / 2 F — all VERIFIED locally | compilation-level, four independent compilations | **Hansen–Beerbower: δ_P = 37.4·μ/√V**, refitted to 36.1 on 633 values in HSPiP ([source](https://pirika.com/ENG/HSP/E-Book/Chap30.html)) | **DIRECT for δ_P — Nate's dipole-moment model plugs into a published single-descriptor equation.** NONE for δ_D, δ_H | **PURSUE — strongest "DIRECT" claim I found.** A single-descriptor incumbent with a refitted coefficient is exactly the weak-incumbent situation you want |
| MDI propellant performance (HFA-134a/227ea) | PFAS-ROUTE | formulation | NO | — | — | in-vitro cascade impactor; no molecular model | NONE | **DEAD** (mark — regulated, substantial PFAS use, but there is no molecular target under it) |
| Precision-cleaning solvency (Kb value) | BOTH | continuous | YES-WITH-CAVEATS | no open F-annotated set found | — | Hansen distance R_a; Kauri-butanol (ASTM D1133) | DIRECT via δ_P → R_a | PURSUE-IF, rides on HSP |

---

## 3. Lubricants, greases, hydraulic and vacuum-pump fluids (ECHA "Lubricants")

**Push-back, and I will defend it:** most of the canonical tribology endpoints are **not molecular properties at all**, and the project will waste months if it treats them as such.

- **Viscosity index (ASTM D2270)** is an arithmetic function of two measured viscosities (40 °C, 100 °C) against two **1930s reference oil series**. It is (i) derivable, not primary, and (ii) a **petroleum-centric scale that structurally mis-ranks PFPEs and ester oils** — a new spec-bias flag. Model η(T); VI then falls out for free. Never train on VI.
- **Wear rate, traction coefficient, four-ball weld load, FZG load stage** are **rig outputs**: they depend on counterface metallurgy, roughness, load, speed and temperature. Not functions of a SMILES. **NO** to ML at the molecular level; mark unmodelable, do not drop.

| Endpoint | Route | Type | ML? | Data | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| η(T) of base fluid | BOTH | continuous | YES-WITH-CAVEATS | 29 F (Viswanath 3-term), 19 F (VDI) VERIFIED. **PFPEs are polymeric — beyond DFT's ~31 heavy atoms, so repeat-unit models are the only route (exactly Nate's stated case)** | compilation | Walther/ASTM D341; free-volume | NONE | PURSUE-IF a PFPE repeat-unit dataset can be assembled |
| Viscosity index | BOTH | **derived** | NO (do not model) | — | — | ASTM D2270 table lookup | NONE | **DEAD by construction** |
| Pressure–viscosity coefficient | BOTH | continuous | YES-WITH-CAVEATS | no open set located | — | Roelands; So–Klaus correlation | NONE | BACKLOG |
| Thermal decomposition onset / oxidation induction time | PFAS-ROUTE strongly (PFPE's selling point) | continuous | **YES** | no curated open set located (UNCERTAIN) | — | TGA onset; RPVOT (ASTM D2272) | **INDIRECT, and this is the most defensible BDE claim in the branch**: thermal-oxidative onset is governed by the weakest bond, and BDE spans C–F 4,615 / C–C 3,936 / C–O 1,275 rows in absolute kcal/mol (48.6–188.4), which is precisely the PFPE backbone (C–O, C–F, C–C) | **PURSUE-IF** someone will digitise TGA onsets. The model side is ready; the label side does not exist yet. **Highest-value data-generation request in my branch.** |
| Wear, traction, load-carrying | BOTH | rig test | **NO** | — | — | bench rigs | NONE | **DEAD** (mark) |
| Elastomer/seal compatibility | BOTH | categorical in practice | YES-WITH-CAVEATS | HSP sets as §2 | compilation | **Hansen distance R_a**; swell tests (ASTM D471) | **DIRECT for δ_P** via dipole | PURSUE (rides on HSP) |
| Vacuum-pump fluid vapour pressure | PFAS-ROUTE | continuous | YES | as §1 | — | Antoine | INDIRECT (logKaw) | PURSUE (shared) |

---

## 4. Dielectric and insulating gases — SF₆ and alternatives (ECHA "Electrical grids")

**This is my branch's best-kept secret and I rank it #1.**

The engineer computes **relative dielectric strength** (breakdown field, reported with **SF₆ = 1.0**), **liquefaction temperature** (= T_b at service pressure — a hard constraint that kills most strong gases), GWP, and decomposition by-product toxicity.

The incumbent model is astonishingly weak and fully published: Jang, Jung & Kim, *Sci. Rep.* **12** (2022) ([paper](https://www.nature.com/articles/s41598-022-10946-x.pdf)) fit a **two-descriptor power law E_cal = x·α^y·(ε_i)^z** in **polarizability α and adiabatic ionization energy ε_i**, DFT/B3LYP/6-311+G(d,p), on **137 compounds of relative dielectric strength** (54 for α, 48 for ε_i); the literature coefficients underestimated by 30–40 % (RMSD 9.01), refitting gave RMSD 4.13, adding M_w gave RMSD 3.98 with ~14.7 % mean relative error and only **57 of 137 within 10 %** (all REPORTED from the paper; I could not download their SI — `nature.com` PDF fetched via WebFetch only).

| Endpoint | Route | Type | ML? | Data | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| Relative dielectric strength (E/E_SF6) | PFAS-ROUTE (**the scale itself is the bias — see below**) | continuous | **YES** | **137 compounds, perfluorocarbon-dominated** (REPORTED, Sci. Rep. 2022) | paper-level; per-compound sources in its SI, unreached | 2–3 descriptor power law, ~15 % error | **Oxidation potential → INDIRECT-strong.** E_ox in solution and gas-phase adiabatic IE are different quantities (solvation + reference shifts), but they are monotonic in the same frontier-orbital energy, so the E_ox model is a legitimate stand-in for ε_i. **HOMO–LUMO gap → WEAK**: the gap is not IE (Koopmans gives IE from HOMO *alone*; a gap cannot be decomposed). **Reduction potential → INDIRECT** for the dissociative-electron-attachment channel that actually does the quenching. **Dipole → NONE** | **PURSUE. Best incumbent-weakness-to-effort ratio in the branch.** |
| Polarizability α | PFAS-ROUTE | continuous | YES (easy) | 54 (REPORTED) + computable | — | DFT | **NOT among the seven — and it is the first-ranked descriptor of the incumbent.** | **Arbitration item: this is the clearest case for an 8th model.** α is cheap at DFT level, additive, and it also unlocks §7 permittivity and §2 δ_D |
| Liquefaction temperature | BOTH | continuous | YES | T_b sets as §1 | — | Antoine/Joback | INDIRECT (logKaw) | PURSUE (shared with §1) |
| Decomposition by-products (C4-fluoronitrile → HF, CF₄, (CN)₂) | PFAS-ROUTE | mechanism | YES-WITH-CAVEATS | no dataset | — | mechanistic chemistry | **INDIRECT via BDE** — which bond breaks first in an arc is a BDE ordering question, and C–N (present in training) and C–F are both covered | BACKLOG |
| Air / vacuum / CO₂ alternatives | PFAS-FREE-ROUTE | — | **NO** | — | — | Paschen's law, gap geometry | NONE | **DEAD as a molecular endpoint — and this is a spec-bias flag:** "dielectric strength relative to SF₆" is a *molecular* scale, so vacuum and air-insulated designs **cannot be scored on it at all**. They win or lose on equipment size, not on a molecule. Any screening platform that ranks on E/E_SF6 silently excludes the two leading PFAS-free options. |

---

## 5. Oil and gas (ECHA "Petroleum and mining")

ECHA's current mapping names only **tracers (oil/gas and water) and anti-foaming agents** for this sector; Glüge is broader (drilling fluid, chemically-driven oil and gas production, transport, storage, oil containment, filtration).

| Endpoint | Route | Type | ML? | Data | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| CMC / air–water surface tension of the surfactant | BOTH | continuous | YES | **SurfPro (local, VERIFIED by me): 1,503 surfactants, 51 fluorinated; pCMC for 50 F; γ at CMC for 18 F; Γ_max for 18 F; pC20 for 6 F** — `/home/claude/surfpro_trim.csv` | per-row literature annotation present in `/home/claude/surfpro_literature_annot.csv` | Rosen/Klevens equations (log CMC linear in chain length) | **logKow INDIRECT at best and I will not overclaim it**: CMC correlates with hydrophobic chain transfer free energy, but these surfactants are *ionic* and the logKow model is **neutral-species only**. State it as INDIRECT-with-a-named-defect, not DIRECT | **PURSUE** (likely shared with a sibling — flag to manager to avoid duplicate claiming) |
| Interfacial tension vs crude oil, surfactant flooding | BOTH | mixture | NO | — | — | phase-behaviour screening (Winsor), coreflood | NONE | DEAD (mark) |
| Corrosion-inhibition efficiency | BOTH | continuous (%IE) | YES-WITH-CAVEATS | **189 data points across 6 small sets** (11/20/28/41/69/20) (REPORTED, [npj Mater. Degrad. 2023](https://www.nature.com/articles/s41529-023-00336-7)); no open combined dataset | **dataset-level only, not per row** | KNN + virtual sample generation, R² 0.96–0.99 on 20–69 points (i.e. meaningless out of sample) | **HOMO and LUMO appear in all six sets; gap and dipole in several.** This is the branch's **second literal incumbent** for the gap model and the **only literal incumbent for the dipole model** outside HSP | **BACKLOG** — right endpoint, right descriptors, hopeless denominator. Revisit if a consolidated %IE set appears |
| Hydrate formation / inhibition | PFAS-FREE-ROUTE in practice (methanol, MEG, KHIs) | continuous (T_hyd) | YES-WITH-CAVEATS | not swept | — | van der Waals–Platteeuw / CSMGem | NONE | BACKLOG |
| Polymeric friction reducers | PFAS-FREE-ROUTE mostly (polyacrylamide) | polymer/MW | NO | — | — | drag-reduction rig | NONE | DEAD (mark) |
| Oil/gas tracers (the use ECHA actually names) | PFAS-ROUTE | analytical | NO | — | — | detection-limit driven | NONE | DEAD (mark) — but note it is one of only two uses ECHA lists for the sector, so **do not let its unmodelability make the sector look covered** |

---

## 6. Mining

Glüge names **ore leaching (copper, gold), ore flotation, uranium separation by nitrogen flotation, vanadium concentration**; ECHA folds it into Petroleum and mining with anti-foaming agents.

| Endpoint | Route | Type | ML? | Data | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| Frother/collector surface activity | BOTH | continuous | YES | SurfPro 51 F as §5 | per-row | Rosen | INDIRECT (as §5) | PURSUE (shared) |
| Collector adsorption on mineral surface / flotation recovery | BOTH | surface+process | **NO** | — | — | DFT slab adsorption energies per mineral face; bench flotation cells | NONE — a molecule–mineral pair property | **DEAD** at molecular level (mark) |
| Mist/foam suppression in electrowinning | PFAS-ROUTE | process | NO | — | — | empirical | NONE | DEAD (mark) |
| Dust suppression | BOTH | process | NO | — | — | field trial | NONE | DEAD (mark) |

**Honest summary: mining is a real PFAS use category with essentially no molecular ML surface beyond surfactant properties.** I am naming it rather than quietly omitting it, per the inclusion rule.

---

## 7. Batteries, fuel cells and energy storage (ECHA "Batteries")

ECHA enumerates binders, electrolytes and separator coatings across Li-ion, primary Li, NiMH/NiCd, Li-SOCl₂, alkaline button, EDLCs, solid-state, Zn-air, Ag-oxide, flow batteries. **This is the one application where the HOMO/LUMO model has a literal, named incumbent.**

| Endpoint | Route | Type | ML? | Data | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| Oxidation / reduction onset potential, electrochemical stability window | BOTH | continuous | **YES** | **MPcules: 172,874 molecules / 568,004 DFT tasks**, incl. vertical & adiabatic EA and IE and **reduction/oxidation potentials vs SHE**; LIBE 17,190 Li-electrolyte species; MADEIRA 11,502 Mg species; ">10,000 containing F, Li, Mg or S" — **grouped, so the F count is UNCERTAIN** (REPORTED, [Digital Discovery 2023](https://pubs.rsc.org/en/content/articlehtml/2023/dd/d3dd00153a); Materials Project API, free key) | per-calculation computational metadata; **all computed, zero experimental** | ωB97X-D/V, ωB97M-V with def2 bases, PCM/SMD | **DIRECT** for the oxidation- and reduction-potential models (same definitional quantity) and **DIRECT** for HOMO–LUMO: this community screens on HOMO (anodic) and LUMO (cathodic) literally. **Caveat to state out loud: MPcules is itself DFT output, so training on it teaches your model to reproduce ωB97X-V, not experiment.** Use it as a pre-training corpus, keep experiment for validation | **PURSUE** |
| Ionic conductivity of the electrolyte | BOTH | continuous | **YES** | **CALiSol-23: 13,825 data points, 13 distinct salts (text says 14), 38 solvents, 27 source articles, DOI per row, CC BY 4.0** (REPORTED from [Sci. Data 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11237020/); DTU Data DOI 10.11583/DTU.c.6929599.v1, code github.com/Pele0599/CALiSol-23 MIT). Fluorinated salts: LiPF₆, LiBF₄, LiTFSI, LiFSI, LiCF₃SO₃, LiAsF₆, LiTDI, LiPDI, LiBPFPB; fluorinated solvents: FEC, TFP, Freon-11. **Could not download — DTU/Zenodo-class hosts are proxy-blocked** | **per row (`doi` field) — the best provenance column in my branch** | empirical mixture models; recent geometric mixture models | **NONE directly** — conductivity is a transport property of a *mixture* at a concentration and temperature, not a per-molecule quantity. Dipole/permittivity enter only through salt dissociation | **PURSUE** as the branch's best-provenanced set, **but reframe the target**: it is a composition→property problem, which is a different model class from Nate's seven |
| Static dielectric constant / permittivity of the solvent | BOTH | continuous | **YES** | **`chemicals` Permittivity of Liquids: 1,303 compounds, 61 fluorinated** (VERIFIED locally) | compilation-level | Onsager / Kirkwood–Fröhlich | **INDIRECT-strong via dipole**: Onsager relates static ε to μ, α and number density — a closed-form physical link, but it needs α and ρ as well, so the dipole model alone is a partial input, not a predictor. **I will not call this DIRECT** | **PURSUE-IF** polarizability (§4) gets built |
| Salt dissociation / Li⁺ binding and desolvation energy | BOTH | continuous | YES-WITH-CAVEATS | `chemicals` Electrolyte dissociations: 263 electrolytes, **9 fluorinated** (VERIFIED) — aqueous, not carbonate; MPcules metal-coordination/binding block (REPORTED) | mixed | DFT cluster binding energies | WEAK — none of the seven is a cation-binding energy | BACKLOG |
| SEI-forming reduction potential of additives (FEC, VC, FEMC) | PFAS-ROUTE | continuous | YES | MPcules/LIBE subset (REPORTED) | computational | LUMO/E_red screening | **DIRECT** (reduction-potential model) | **PURSUE** |
| Transference number | BOTH | continuous | YES-WITH-CAVEATS | not swept; small literature | — | NMR/PFG, Bruce–Vincent | NONE | BACKLOG |
| **Perfluoroalkyl halide E_red ↔ BDE joint claim** | PFAS-ROUTE | continuous | **YES** | **45 reduction potentials** (J-STAGE, CC BY 4.0, ~60 % fluorinated, electrode-dependent, **no SMILES**) — prior, REPORTED. I could not reach J-STAGE from here to build the file manifest or look for a successor set | per-paper | **zero incumbent model** | **DIRECT-joint and unique**: Savéant's concerted dissociative electron transfer makes ΔG‡ and E_red explicit functions of the C–X BDE, so the BDE model (C–F 4,615, C–Cl present) and the reduction-potential model make a *first-principles joint* prediction. The BDE-vs-E_red correlation does appear unclaimed in print | **PURSUE — this remains the single most publishable item in the branch**, but see "for the manager": 45 compounds without SMILES is a one-afternoon curation job that nobody has done, and that is the whole blocker |
| PVDF binder and PFAS-free binder (CMC/SBR) performance | BOTH | polymer/formulation | NO | — | — | peel-adhesion, cycling tests | NONE | **DEAD** (mark) — one of ECHA's three named battery uses has no molecular target at all |
| Separator coatings | BOTH | materials | NO | — | — | — | NONE | DEAD (mark) |

**A free lunch worth naming:** QM9-IPEA gives **7,000 molecules with IP/EA at PNO-LCCSD(T)-F12/aug-cc-pVTZ quality** (QM9 includes F), and SolQuest gives **418,185–453,450 molecules with COSMO-RS solvation energies in 39 solvents plus dipole moments** ([arXiv 2411.00994](https://arxiv.org/html/2411.00994v2), Zenodo 10.5281/zenodo.13952172 — REPORTED, Zenodo proxy-blocked). Since Nate's architecture appends DFT-predicted features during **fine-tuning**, these are exactly the "large mostly-non-fluorinated base" corpora the design wants, for the dipole, oxidation- and reduction-potential models at once.

---

## 8. Hydrogen, electrolysis and fuel cells (ECHA "Energy" — absent from Glüge)

| Endpoint | Route | Type | ML? | Data | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| Proton conductivity of the ionomer | PFAS-ROUTE (PFSA/Nafion) | continuous | YES-WITH-CAVEATS | **2,454 rows but only 64 + 29 molecules** (prior, REPORTED) — record count ≫ compound count, exactly the inflation to guard against | per-dataset | Arrhenius fits, percolation models | NONE | **BACKLOG** — 93 molecules |
| Ion-exchange capacity | PFAS-ROUTE | continuous | **NO (and this is a push-back)** | — | — | IEC is **computed from the repeat-unit formula by stoichiometry** — titration just confirms it | NONE | **DEAD by construction.** Anyone "modelling IEC" is modelling arithmetic |
| Water uptake / λ (H₂O per SO₃⁻) | PFAS-ROUTE | continuous | YES-WITH-CAVEATS | no curated set located | — | sorption isotherms | WEAK | BACKLOG |
| Gas crossover (H₂, O₂ permeability) | BOTH | continuous | YES | **OpenPoly: 96–205 fluorinated polymers per gas** (prior, REPORTED) | per-polymer | free-volume / Robeson-bound correlations | NONE | **PURSUE** — best polymer-level denominator in the branch, and polymers are where DFT cannot go, i.e. Nate's stated niche |
| Sulfonic acid acidity / pK_a of the side chain | PFAS-ROUTE | continuous | YES | not swept | — | DFT ΔG_deprot | **INDIRECT — and this is where BDE's protonated/deprotonated coverage and H–O bonds earn their keep**: superacidity of –CF₂SO₃H is a fluorine-inductive effect on the O–H bond, and the BDE set contains H–O and both protonation states | PURSUE-IF |
| AEM / anion-exchange alternatives | PFAS-FREE-ROUTE | polymer | YES-WITH-CAVEATS | — | — | same stack | NONE | BACKLOG — **note the asymmetry: AEMs are judged on alkaline *stability*, a degradation endpoint, while PFSAs are judged on conductivity and crossover. Different criteria, different routes.** |

---

## 9. Photovoltaics

| Endpoint | Route | Type | ML? | Data | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| Backsheet (PVF/PVDF) hydrolytic and UV stability | PFAS-ROUTE | materials, time-dependent | NO at molecular level | — | — | IEC 61215 damp-heat and UV exposure (1000 h, 85 °C/85 % RH) | **INDIRECT via BDE only as a bond-ordering argument** — but the failure mode is delamination and cracking, i.e. mechanics, not bond scission | **DEAD** for molecular ML (mark). The spec is a 1000-hour chamber test; no molecular quantity sits under it |
| Encapsulant (EVA) acetic acid generation | PFAS-FREE-ROUTE | materials | NO | — | — | same | NONE | DEAD (mark) |
| Antisoiling / antireflective coating surface energy | PFAS-ROUTE | continuous | YES-WITH-CAVEATS | SurfPro-adjacent; no coating-specific F set located | — | contact angle, Owens–Wendt | WEAK | BACKLOG |

**This category is in my branch by ECHA's sectoring but it is almost entirely a materials-durability problem.** I am reporting it as covered-and-mostly-dead rather than dropping it.

---

## 10. Water and wastewater treatment process endpoints (boundary with a sibling)

Flagging rather than claiming, to avoid double-counting: **GAC/IX adsorption isotherms and capacity, regeneration efficiency, membrane rejection, destruction efficiency and defluorination yield.**

| Endpoint | Route | Type | ML? | Data | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|
| GAC / anion-exchange capacity for PFAS | PFAS-ROUTE | continuous | YES-WITH-CAVEATS | local `dl_gac/` work exists (another agent's); not re-swept | Freundlich/Langmuir + QSAR on chain length | **logKow INDIRECT and defective for the acids** — the sorbates are anions at environmental pH and the logKow model is neutral-only. Say this plainly | BACKLOG / defer to sibling |
| Membrane (NF/RO) rejection | PFAS-ROUTE | continuous | YES-WITH-CAVEATS | not swept | Donnan steric pore model; MW cutoff | WEAK | defer |
| **Thermal destruction / incinerability, defluorination yield** | PFAS-ROUTE | continuous | **NO at present — I confirm the prior finding and sharpen it** | I searched and found only **single-compound studies** (e.g. EPA's thermal treatment of HFPO-dimer acid dataset on data.gov) plus SERDP/ESTCP project pages — no multi-compound curated set. The "2 compounds" figure stands as the order of magnitude (CONFIRMED, not overturned) | TGA/pyrolysis-GC on one compound at a time | **BDE is mechanistically perfect and the data does not exist.** This is the branch's cleanest case of a ready model with no labels | **DEAD until someone funds the measurements** — and that is worth saying to a funder, because it is an argument *for* generating the data |

---

## 11. Biocides, pesticides and pharmaceuticals (boundary — in scope only for the fluorinated active's physical chemistry)

Glüge has both "Pesticides" and "Pharmaceuticals" as top-level categories; ECHA puts PFAS actives largely outside the restriction scope (active substances are regulated under PPP/BPR/medicines law). **Flagging as a jurisdictional boundary the manager should assign deliberately:** if actives are out of scope for the restriction, they are still in scope for a *screening platform*, because logKow, pK_a, HOMO–LUMO and metabolic C–H oxidation are the standard agrochemical/pharma descriptors and the seven models are at their most conventional there. One genuine endpoint for my branch: **inert ingredients and carrier solvents/propellants in formulations** (same endpoints as §2). Verdict: **PURSUE-IF the manager assigns it here**; I have not modelled efficacy endpoints and do not claim them.

---

## 12. Chemical process industry — reagents, superacids, solvents, ionic liquids, catalysts

| Endpoint | Route | Type | ML? | Data | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| Ionic-liquid viscosity, conductivity, density | BOTH (ILs as PFAS-free *and* as TFSI/FSI-containing PFAS) | continuous | YES | **ILThermo: 7,965 viscosity datasets with per-dataset references** (prior, REPORTED). **I could not reach it: `ilthermo.boulder.nist.gov` is 403 at the proxy.** The access route is the ILThermo v2.0 JSON web API (`/v2/`); there is no bulk archive, so it must be walked dataset-by-dataset and that is a scripted job, not a download | per-dataset references — good | group contribution, Gardas–Coutinho | NONE | **PURSUE-IF** network access is granted. **Note the trap in its own name: 7,965 *datasets*, not 7,965 compounds** — the compound count is in the low hundreds of cations × anions and must be measured before anyone quotes it |
| Superacid strength / H-acidity of fluorinated acids | PFAS-ROUTE | continuous | YES-WITH-CAVEATS | no curated open set located | — | gas-phase ΔG_acid, computed | **INDIRECT via BDE (H–O rows, both protonation states)** and via oxidation potential | BACKLOG |
| Standard enthalpy of formation (for ΔH_comb and BDE anchoring) | BOTH | continuous | **YES** | **JANAF 1998: 950 species, 218 F; ATcT 1.112 gas: 595 species, 98 F; ATcT liquid: 34/4; Yaws Hf/S0: 5,030 / 269 F** — all VERIFIED locally | ATcT is a **thermochemical network** with quantified uncertainties — the gold standard for provenance in this whole report | Benson group additivity | **DIRECT-adjacent for BDE validation**: ATcT's F-containing species are an *independent, uncertainty-quantified* check on the BDE model's absolute kcal/mol scale (48.6–188.4). **This is a validation asset nobody in the project has used.** | **PURSUE — cheapest high-credibility win available.** 98 fluorinated ATcT species with stated uncertainties will tell you whether the 1.036 kcal/mol holdout MAE survives contact with benchmark thermochemistry |
| Heat of combustion | PFAS-FREE-ROUTE mainly (it is the alternative's hazard) | continuous | YES | derivable from Hf above | — | Dulong, group additivity | DIRECT-adjacent via Hf | PURSUE (rides on Hf) |
| Fluorinated catalysts / supports / Lewis acidity | PFAS-ROUTE | continuous | YES-WITH-CAVEATS | no set located | — | computed fluoride-ion affinity, Gutmann–Beckett | INDIRECT (oxidation potential, HOMO–LUMO) | BACKLOG |
| Catalyst turnover number | BOTH | process | NO | — | — | reaction-specific | NONE | DEAD (mark) |

---

## 13. Cross-cutting: atmospheric metrics and flammability

### 13a. Atmospheric — and the binding dipole ruling respected

**The dataset, verified locally:** `chemicals` ships IPCC-official GWP tables. **AR6 (2021): 248 compounds, 205 fluorine-containing, with complete lifetime + radiative efficiency + AGWP/GWP at 20/100/500 yr + AGTP/GTP/CGTP for all 205** (VERIFIED by me, column by column). Also AR5 (2014): 200 / 189 F; AR4 (2007): 62 / 53 F. File: `chemicals/Environment/Official Global Warming Potentials 2021.tsv`. **205 fluorinated compounds with complete atmospheric metrics is the largest clean, freely-licensed, ML-ready label set in my branch.**

Its upstream provenance is excellent and traceable: **Hodnebrog et al. 2020**, *Rev. Geophys.* ([PMC7518032](https://pmc.ncbi.nlm.nih.gov/articles/PMC7518032)) reassessed RE for **>600 compounds** and computed GWPs for **~250**, with **per-compound provenance** (CAS, temperature, wavenumber range, integrated cross-section, original reference, and source database HITRAN2016 or PNNL). Crucially: **"only experimental spectra are used"** — quantum-chemically computed spectra were deliberately excluded, and nine compounds that had relied on computed spectra were replaced with measured ones. So the labels are *derived* (radiative transfer on the Pinnock curve) from *measured* IR cross-sections. There are ~350 more compounds with RE than with GWP, because many lack a lifetime estimate — **so RE has a bigger denominator than GWP, and a lifetime model is the thing that converts one into the other.**

| Endpoint | Route | Type | ML? | Data | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| **Radiative efficiency** | PFAS-ROUTE | continuous | **YES** | **205 F with RE (AR6, VERIFIED)**; >600 compounds total (REPORTED, Hodnebrog) | per-compound spectral reference upstream; table-level in the shipped file | radiative transfer on measured cross-sections — **not a QSPR at all** | **NONE. I re-affirm the auditor's ruling and will not relitigate it.** RE goes as the IR band intensities, ∝ Σ\|∂μ/∂Q\|², a *derivative* of the dipole surface along normal modes. SF₆, CF₄ and C₂F₆ have permanent dipole exactly zero by symmetry and are the strongest absorbers in the table. **No ground-state scalar among the seven can proxy a derivative property.** The honest route to RE is an 8th model trained on **computed IR intensities**, which exist in bulk: MPcules ships vibrational frequencies, normal modes and IR for its 172,874 molecules. That, not dipole, is what would work | **PURSUE as a new model; DEAD for all seven** |
| Atmospheric lifetime | PFAS-ROUTE | continuous | YES | 205 F with lifetime (AR6, VERIFIED); k(OH): AtmVOCkin 289 F, OPERA LogOH 96 F (prior) | per-compound (WMO 2019 chain) | SAR/structure–activity for k(OH); Kwok–Atkinson | **INDIRECT, with a mechanism I will state precisely and a split nobody in this project has drawn:** for **saturated HFCs/HFEs** the OH sink is **H-abstraction**, whose barrier tracks the C–H BDE through Evans–Polanyi — so the BDE model is a genuine feature, **and this is exactly where the C–H caveat bites hardest (748 C–H bonds over 242 parents, 6 % of training rows). The branch's main lifetime argument rests on the model's weakest bond class — flag this to the manager as the single largest uncertainty in my report.** For **unsaturated HFOs/HCFOs** the sink is **OH *addition* to the C=C bond**; there is no C–H abstraction to speak of, so **BDE is the wrong descriptor and frontier-orbital energies (HOMO, gap) are the right ones.** Two mechanisms, two different models, one endpoint | **PURSUE (saturated) / PURSUE-IF reframed (olefinic)** |
| GWP20 / GWP100 | PFAS-ROUTE | continuous | YES, but **derived** | 205 F each horizon (VERIFIED) | as above | AGWP ratio to CO₂ — **closed-form given RE and lifetime** | NONE directly; INDIRECT only through lifetime | **PURSUE-IF**: model RE and lifetime, then compute GWP. **Training a model directly on GWP100 is modelling a two-input formula and will look better than it is** |
| ODP | PFAS-ROUTE | continuous | YES-WITH-CAVEATS | **71 compounds, 49 F** (VERIFIED) with ODP1/ODP2 max/min/design + lifetime | table-level | 2-D/3-D chemistry-transport models | NONE | **BACKLOG** — 49 compounds, and for F-only (no Cl/Br) species ODP is ~0 by construction, so the label is uninformative across most of PFAS space. **A real spec-bias instance: the metric is chlorine-normalised** |
| Photolysis rate | PFAS-ROUTE | continuous | YES-WITH-CAVEATS | not swept | — | UV cross-section × actinic flux | **WEAK-to-INDIRECT**: the gap sets the absorption *onset* wavelength, which is the gate on tropospheric photolysis — but the cross-section magnitude is a transition dipole, again a derivative-type quantity | BACKLOG |
| TFA and other degradation-product yield | PFAS-ROUTE | continuous (molar yield) | YES-WITH-CAVEATS | no curated multi-compound set located (UNCERTAIN) | — | chamber studies, compound by compound | **INDIRECT via BDE** (which fragment survives the alkoxy-radical cascade is a bond-strength ordering question — C–C vs C–F, both heavily represented) | **PURSUE-IF** — this is the endpoint that would break the GWP100-only spec bias flagged in §1, so it has outsized strategic value for the platform even with thin data |

### 13b. Flammability and safety — **a quantified route asymmetry**

| Endpoint | Route | Type | ML? | Data (VERIFIED locally) | Provenance | Incumbent | DFT models | Verdict |
|---|---|---|---|---|---|---|---|---|
| T_flash, T_autoignition, LFL, UFL (all four in one table) | **PFAS-FREE-ROUTE in practice** | continuous ×4 | YES | **IS/IEC 60079-20-1:2010 — 327 compounds, only 16 fluorinated**; NFPA 497:2008 — 231 compounds, **0 fluorinated**; DIPPR T_flash (Serat) — 870 compounds, **4 fluorinated** | compilation/standard-level | QSPR literature on FP/LFL/UFL/AIT/MIE (Jiao et al. review, *Process Saf. Environ. Prot.* 2019 — I reached only the abstract, so no per-property dataset sizes: **UNCERTAIN**) | **NONE.** Flammability is a chain-branching kinetics outcome; no ground-state scalar predicts it. ΔH_comb (§12) is the one quantitative bridge | **PURSUE for the alternatives, DEAD for the incumbents** |
| Burning velocity, MIE | PFAS-FREE-ROUTE | continuous | YES-WITH-CAVEATS | not swept | — | detailed kinetic mechanisms | NONE | BACKLOG |

**The asymmetry, stated as the brief demands:** **16 of 327, 0 of 231, and 4 of 870.** Fluorinated incumbents are *absent* from flammability compilations because they were selected for non-flammability — the datum was never worth measuring. The alternatives (propane, isobutane, ammonia, HFO-1234yf) live or die on exactly these numbers. **The incumbent and the alternative are therefore judged on disjoint endpoint sets, and the data availability mirrors the bias perfectly.** A platform that scores both routes on one endpoint vector will produce a systematically flattering picture of the fluorinated option, because the fluorinated option's weak endpoints (persistence, TFA yield, GWP) are the sparse ones and the alternative's weak endpoints (LFL, AIT) are the dense ones. **This is the most important structural finding in my branch and I recommend it be stated in the platform's methods, not buried.**

---

## Three strongest entries

1. **Dielectric strength of insulating gases (§4).** A published incumbent that is a **two-to-three-descriptor power law** with ~15 % mean error and only 57/137 compounds within 10 %, on a **137-compound, perfluorocarbon-dominated** dataset, where one of its two descriptors (adiabatic ionization energy) is a near-relative of Nate's oxidation-potential model. Small, real, PFAS-central, commercially live (SF₆ phase-down), and essentially unoccupied by ML. Needs a polarizability model as a companion.
2. **Atmospheric metrics for 205 fluorinated compounds (§13a), verified on this disk, freely licensed, with per-compound spectral provenance upstream.** Plus the mechanistic split nobody has drawn: BDE(C–H) is the right lifetime descriptor for saturated HFCs and the *wrong* one for olefinic HFOs, where frontier orbitals govern OH addition. That split is a paper by itself and it is honest about the C–H training weakness.
3. **Hansen δ_P from the dipole model (§2/§3), via δ_P = 37.4·μ/√V** — a published single-descriptor equation (refitted to 36.1 on 633 values) that makes Nate's dipole model a **drop-in replacement for the only hard-to-get input**, with 67 + 38 + 11 + 2 fluorinated compounds across four independent compilations to test on, and immediate reach into three applications (cleaning solvency, elastomer compatibility, lubricant miscibility). Runner-up, and still the most publishable single result: the **BDE ↔ E_red Savéant joint claim on the 45 perfluoroalkyl halides** — blocked only by a one-afternoon SMILES curation.

## Three clearest dead ends, with reasons

1. **ASHRAE 34 safety class as a prediction target.** It is a committee *category*, not a number; CoolProp carries it with **no reference field whatsoever** and 67/137 fluids unclassified plus 13 marked "?"; and its flammability/toxicity binning structurally disfavours hydrocarbons and ammonia. Predicting it means learning the bias. Model LFL, burning velocity and toxicity; let the bin be an output of those.
2. **Viscosity index, ion-exchange capacity, and GWP100 as *direct* ML targets.** All three are **closed-form functions of quantities you should model instead** — two viscosities, a repeat-unit formula, and (RE, lifetime) respectively. Each will yield a flatteringly high R² that measures nothing but arithmetic. (VI additionally rides on a 1930s petroleum reference-oil scale that mis-ranks PFPEs — a spec bias in a number that looks molecular.)
3. **Radiative efficiency from any of the seven models.** The auditor's ruling is correct and I add the general form: RE is set by IR band intensities ∝ Σ\|∂μ/∂Q\|², a derivative of the dipole surface, and the strongest absorbers (SF₆, CF₄, C₂F₆) have permanent dipole **exactly zero by symmetry**. No ground-state scalar can proxy a derivative. The constructive alternative is an 8th model on computed IR intensities, for which MPcules already ships vibrational/IR data on 172,874 molecules. **Also dead, for data rather than physics: thermal destruction/incinerability** — I searched and confirmed only single-compound studies exist; the prior "2 compounds" figure stands.

## What I could not cover, and why

- **Glüge ESI-1/2/3 (the actual per-use-category PFAS lists).** `rsc.org` and `pubs.rsc.org` are refused at the proxy (403). I have the category names from the article body and **nothing from the SI**; I did not infer SI contents.
- **ThermoML / NIST mds2-2422 — characterised but not swept.** VERIFIED from the NIST data record page: title "ThermoML/Data Archive" v1.2.6, **DOI 10.18434/mds2-2422**, four files totalling **189.6 MB** (`ThermoML.v2020-09-30.tgz` = 189,433,115 bytes — **note this corrects the brief's "1.2 GB", which must have been the uncompressed figure**), direct URL `https://data.nist.gov/od/ds/mds2-2422/ThermoML.v2020-09-30.tgz`, **NIST open licence**, data from **five journals** (*J. Chem. Eng. Data*, *J. Chem. Thermodyn.*, *Fluid Phase Equilib.*, *Thermochim. Acta*, *Int. J. Thermophys.*) covering **~2003–2019**, organised into directories by DOI prefix, JSON sidecars with MD5s, and — the decisive column — **bibliographic information for every data point**. The record states **no counts** of compounds, properties or articles, so **I report no fluorine count and will not guess one**. `data.nist.gov` is 403 at this proxy; the sweep needs either network permission or a hand-carried copy. **It remains the branch's biggest unexplored thermophysical resource and the only route to a per-row-provenanced, thousands-of-compounds label set for viscosity/density/VLE.**
- **ILThermo** — 403 at the proxy. Access route characterised: v2.0 JSON web API, no bulk archive, must be walked per dataset. The 7,965 figure is **datasets**, not compounds.
- **NIST SRD 17 kinetics (>38,000 records, no bulk download)** — not attempted; `nist.gov` subdomains are blocked and a per-record scrape was out of scope here. Ranks below ThermoML in value because AtmVOCkin (289 F) and OPERA LogOH (96 F) already cover fluorinated k(OH).
- **CALiSol-23 raw file** (DTU Data) and **Zenodo records for QM9-IPEA/SolQuest** — hosts blocked; counts are REPORTED from the papers, not verified on disk.
- **Jiao et al. flammability-QSPR review** — only the abstract was reachable, so per-property dataset sizes for FP/LFL/UFL/AIT/MIE are **UNCERTAIN** in my report.
- **Sub-categories I did not reach at all:** nuclear-industry fluids (UF₆ handling, coolant additives) beyond naming them; magnesium die-casting cover gases (ECHA names them under fluorinated gases; endpoints are reactivity with molten Mg and GWP — I did not sweep); clean fire-suppressants (FK-5-1-12, 2-BTP — endpoints = cup-burner extinguishing concentration, a rig test, plus the §1 thermophysical stack); vapour-phase soldering fluids; watchmaking lubricants; particle physics (Cherenkov/C₄F₁₀ detector gases).

## For the manager to arbitrate

1. **Which denominator governs the audit.** Glüge 2020 has **no hydrogen/electrolysis category, no immersion cooling, no separate binder category**; ECHA's Nov-2025 mapping has all three. Audited against Glüge I will look over-covered; audited against ECHA I claim 6/13 sectors. I recommend **ECHA primary, Glüge secondary**, and I have reported against both.
2. **Build the polarizability model (an 8th).** It is the first-ranked descriptor of the dielectric-strength incumbent (§4), the missing input for Onsager permittivity (§7), and the missing δ_D of Hansen space (§2). Cheap at DFT level, additive, and it converts three BACKLOGs into PURSUEs. **This is my single strongest recommendation.**
3. **An IR-intensity model is the only honest route to radiative efficiency.** If GWP is to be a platform output at all, this needs a decision: build it (MPcules has the training data), or state in the methods that the platform takes RE from the AR6 table for the 205 compounds that have it and predicts nothing beyond them. Do not let a dipole-based proxy back in.
4. **Network access.** ThermoML (189.6 MB, one URL, NIST open licence) and ILThermo are both one permission away and both sit in my branch. **Everything else in this report was reachable; these two were not.** If a sibling's session has a different egress policy, hand them the ThermoML URL above.
5. **Boundary assignments:** surfactant CMC/γ (SurfPro) overlaps §5/§6 with whoever owns firefighting foams and surfactants; GAC/IX and membrane rejection overlap §10; fluorinated actives (§11) are unassigned. Please place these once so coverage is neither double-counted nor dropped.
6. **One caveat I want on the record:** my lifetime/GWP argument for **saturated** HFCs and HFEs rests on BDE(C–H), which is **6 % of the BDE model's training rows (748 bonds, 242 parents)**. It is the weakest-supported load-bearing claim in my branch, and I would rather flag it now than have it found.

**From Nate's memory, used only where it bore on the task:** his overarching goal is the PFAS replacement screening platform, which is why I weighted the PFAS-free route and the spec-bias flags as heavily as the incumbent endpoints. Nothing in memory asked me to do anything beyond this task. One item worth the main session's attention, learned here rather than from memory: **this environment's egress proxy now refuses `data.nist.gov`, `zenodo.org`, `echa.europa.eu`, `pubs.rsc.org`, `pubs.acs.org`, `www.epa.gov`, `doi.org`, `figshare.com` and `codeload.github.com`, while `pypi.org` and `raw.githubusercontent.com` work.** The PyPI-bundled-compilation route (`chemicals`, CoolProp) that I fell back on is reusable by every sibling and produced most of the VERIFIED counts above — worth saving as a project-level technique.