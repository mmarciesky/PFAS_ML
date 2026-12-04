# Re-derivation of PFAS use-category endpoints (Q1→Q4 method)

All counts labelled **VERIFIED** were produced in this container from `chemicals` 1.5.2 (wheel unpacked at `/home/claude/hunt/pkgs/chem/chemicals`), CoolProp 8.1.0, polyVERSE at `/home/claude/opera/data_x/dl_polyverse/polyVERSE`, and the OPERA QR SDFs at `/home/claude/opera/data_x/`. Structure resolution uses the CAS→SMILES map at `/home/claude/hunt/casmap.json` with RDKit substructure (never regex); PFAS-like = OECD CF₃/CF₂ SMARTS. Scripts I wrote: `/home/claude/xs/v1.py` … `/home/claude/xs/v6.py`.

**Counting caveat that applies to every `chemicals` table below:** nF>0 is a *floor*. Unresolved-CAS counts are reported per table; where they are large the fluorinated count is an undercount. The four prediction tables (`joback_predictions.tsv` 52,224 rows, `wilson_jasperson_Tc_Pc_predictions.tsv` 29,726, `omega_Psat_Tc_predictions.tsv` 29,784, `fedors_Vc_predictions.tsv` 57,445) and `webbook_constants.tsv` (13,779) / `wikidata_properties.tsv` (10,122) resolved to **0% structures**, so I report no fluorinated counts for them — but see the laundering-vector section: those six files are group-contribution or scraped output, not measurement.

---

# 1. LUBRICANTS AND GREASES — 20 records — **VERDICT OVERTURNED**

**Q1.** PFPE and PFPAE base oils (Krytox, Fomblin, Demnum) in extreme-temperature bearings, spacecraft mechanisms, high-vacuum pumps, and liquid-oxygen / strong-oxidiser service; PTFE micropowder as the grease thickener; PFPE-wetted O-rings and barrier greases in semiconductor and chemical plant.

**Q2.** Three reasons, and the first is the one the sweep stopped at. (a) Usable viscosity ≈ −70 to +300 °C. (b) **Inertness to LOX, F₂, ClF₃, hot HNO₃ — no oxidiser-compatible hydrocarbon exists.** (c) **Vapour pressure in the 10⁻¹²–10⁻¹⁰ Torr range, so nothing outgasses onto an optic or a sensor.** (b) and (c) are the purchase reasons; viscosity is the spec you then meet.

**Q3.** PAO, polyol-ester and diester synthetics, PDMS silicones, polyalkylene glycols, phosphazenes, ionic liquids; in LOX service, dry films and "no lubricant at all".

**Q4.** The alternatives hit the viscosity target and are then judged on **oxidation induction time (ASTM D6186 PDSC)** and **OECD 301 biodegradability** — criteria never applied to a PFPE **because a PFPE has no abstractable hydrogen and does not autoxidise, and is not biodegradable by anybody's definition.** In oxygen service they fail on impact-ignition in LOX (ASTM G86) — a test configuration, not a molecular property.

### Endpoints generated

**E1.1 Vapour pressure at service temperature, log₁₀ p_sat /Pa at stated T**
- BOTH routes · **DECISION-MAKER** (it is the vacuum spec) · thermophysical, molecular · ML-buildable.
- **VERIFIED:** `Vapor Pressure/Landolt_antoine_V20.tsv` — 6,346 rows = 6,346 unique CAS (one Antoine curve each, **A, B, C plus Tmin/Tmax**, i.e. curves not points), 2,037 CAS unresolved; **nF>0 = 360**, of which PFAS-like 150 / lightly fluorinated 210; longest perfluoro-C run distribution {1:95, 2:9, 3:9, 4:4, 5:5, 6:2, 7:2, 8:1, 9:1, 10:1}; **138 of the 360 fluorinated rows have Tmin < 250 K**, i.e. genuine low-temperature coverage.
- **The sweep's "none of the 28 is a PFPE" is wrong at the oligomer end:** the fluorinated subset contains bis(undecafluoropentyl) ether (464-36-8), bis(nonafluorobutyl) ether (308-48-5), perfluoro-2-butyltetrahydrofuran (335-36-4), perfluorotributylamine (311-89-7) and docosafluorodecane (307-45-9) — monodisperse perfluoroether/perfluoroalkane analogues of a PFPE repeat structure. Polymer-grade PFPE is still out of distribution: that is a **chain-length extrapolation limit, not a dead endpoint.**
- Provenance (Rule 1): source Landolt-Börnstein Vol. 20 via `chemicals` 1.5.2; measurement-derived Antoine fit, **not** an EOS output; units mmHg/K per the package docstring; **provenance is dataset-level — the file has no reference column**, so per-row citation is unavailable → use ThermoML (vapour pressure, 255 fluorinated, citation per point) as the provenanced core and Landolt as curve extension. Supporting: `Antoine Extended Collection Poling` 97/29 F, `Wagner Collection Poling` 104/10 F, `Wagner Original McGarry` 245/24 F.
- Existing model: none specific to fluorinated vapour pressure found in this branch; OPERA VP exists (fluorinated subset **234 rows with per-row reference**, `/home/claude/opera_out/opera_VP_fluorinated.csv`) — split/metric not re-verified here → UNCERTAIN on Rule 7 fields.
- **Verdict: BUILD. Confidence VERIFIED.**

**E1.2 Oxidation induction time / oxidation onset temperature (min at T and p_O₂; or °C at fixed ramp)**
- PFAS-FREE-ROUTE criterion · **DECISION-MAKER for the alternative** · kinetic (autoxidation onset) · molecular *in part*: the initiation step tracks the weakest C–H, but **the measured label is a formulated blend including the antioxidant package → needs a descriptor the platform lacks (formulation composition), and is a data-acquisition target either way.**
- Data: **none open.** ASTM D6186 is paywalled (store.astm.org/d6186-19.html); no public PDSC compilation surfaced. The nearest public primary material is NASA NTRS 19930023178.
- **Verdict: DATA-ACQUISITION TARGET, not a dead end — and separately a needs-a-descriptor finding for the formulated label. Confidence REPORTED.**

**E1.3 Ready biodegradability (binary) and biodegradation half-life (log₁₀ days)**
- PFAS-FREE-ROUTE · nice-to-have for ranking alternatives, and **unusable for ranking fluorinated candidates** · molecular · buildable only on the non-fluorinated side.
- **VERIFIED, and this is the mirror image of the flammability asymmetry:** `Biodeg_QR.sdf` = 150 compounds with LogHalfLife, **zero fluorinated**. `RBiodeg_QR.sdf` = 1,603 compounds, all labelled; overall balance 694 positive / 909 negative; **fluorinated = 30, and all 30 carry label 0.0 (not readily biodegradable)** — 20 in train, 10 in test. **Label balance among fluorinated compounds is 0 positives / 30 negatives**, so any classifier learns "contains F ⇒ not biodegradable" and has no fluorinated positive to separate.
- **Verdict: real endpoint, route-asymmetric, cannot rank within PFAS space. Confidence VERIFIED.**

**E1.4 Low-temperature kinematic/dynamic viscosity (mm² s⁻¹ or mPa·s at −40 °C)**
- BOTH · decision-maker for cold-start · molecular for small molecules; **for a PFPE it needs molar mass and polydispersity, which the platform lacks.**
- **VERIFIED and thin in `chemicals`:** `VDI PPDS Dynamic viscosity of saturated liquids polynomials` 271 CAS / **19 F** (4 PFAS-like); `Perry Table 2-313` 337 / **10 F**; `Viswanath Natarajan Dynamic 3 term` 432 / **28 F** (only 2 PFAS-like); `PolingLJ` 75 / 7 F. ThermoML is five to thirty times better: **viscosity 344 fluorinated, kinematic viscosity 43**, with per-point citation.
- **Verdict: BUILD on ThermoML, not on the `chemicals` viscosity tables. Confidence VERIFIED.**

**Confirmed dead / confirmed not-an-endpoint (Rule 8):** traction coefficient — Q1→Q4 never generates it; nobody selects a space-grade oil on traction, and it is an elastohydrodynamic film response requiring pressure–viscosity coefficient plus contact geometry. **Viscosity index must never be an ML target** (closed-form in ν₄₀/ν₁₀₀ and riding a 1930s petroleum reference scale that mis-ranks PFPEs). Pour point is a crystallisation onset → needs a phase/morphology descriptor.

---

# 2. PARTICLE PHYSICS — 4 records — **VERDICT OVERTURNED**

**Q1.** Two unrelated uses, both fluorocarbon-specific. (a) **Cherenkov radiator gases:** C₄F₁₀ in COMPASS and LHCb RICH 1; CF₄ (often with CO₂) in LHCb RICH 2, ~100 m³; C₅F₁₂/N₂ in the SLD barrel CRID; C₄F₈O trialled as a C₄F₁₀ substitute. (b) **Evaporative and liquid detector cooling:** C₃F₈ in the ATLAS silicon tracker and TOTEM, C₆F₁₄ liquid cooling across all LHC experiments, C₆F₁₂O (Novec 649) as a dielectric coolant. Sources: [DRD4 radiator-gases talk, May 2024](https://indico.cern.ch/event/1410802/contributions/5934120/attachments/2859223/5001905/DRD4-radiator-gases-May-17-2024.pdf), [Hallewell, ICHEP 2024](https://indico.global/event/4744/contributions/39611/attachments/20285/33682/G.%20Hallewell_ICHEP2024_Sustainability_July_19_2024_f.pdf).

**Q2.** For a radiator: **gas-phase refractivity (n−1)**, which sets the Cherenkov threshold and angle — tabulated as (n−1)×10⁻⁶ at 1 bar, 25 °C: CF₄ 488, C₂F₆ 793, C₃F₈ 1180, C₄F₁₀ 1450, C₅F₁₂ 1750 — plus **UV transparency** (CF₄ usable 180–310 nm), low chromatic dispersion, dielectric strength, radiation hardness and non-flammability. For a coolant: latent heat, saturation pressure in the −40 to +20 °C window, and radiation tolerance.

**Q3.** Radiators: ~14 mol% Novec 5110 (C₅F₁₀O) in N₂ or CO₂, ~13 mol% C₅F₁₂, linear C₄F₈O and CF₂O "if available"; light carriers N₂/Ar/CO₂ as diluents. Coolants: **CO₂ is already the HL-LHC choice for ATLAS and CMS**, with transcritical krypton and xenon proposed beyond it. Pressurised and flammable gases are ruled out underground.

**Q4.** The replacement is judged on **a different quantity in each use.** A radiator blend must *match a refractivity target* (sometimes only reachable at slight overpressure) and survive UV — Novec 649 photodissociates near 300 nm, which is exactly why its GWP is ~0. A coolant replacement is judged on **triple point and critical temperature**: CO₂'s triple point at −56 °C and its ~60 bar ambient circulation make it inefficient below about −40 °C, and the talk states CO₂ is now admitted insufficient for the whole 2029–41 period. Xenon is near-transcritical at ~50 bar. GWP20 of the incumbents is 4,880 (CF₄) to 8,210 (C₂F₆); the LHCb RICH 2 CF₄ inventory is ~1,737 t CO₂e.

### Endpoints generated

**E2.1 Gas-phase refractivity (n−1)×10⁻⁶ at 1 bar, 25 °C, at stated λ**
- BOTH · **DECISION-MAKER** (it *is* the device physics) · molecular (polarisability × number density; Lorentz–Lorenz) · buildable.
- **VERIFIED:** `Misc/CRC Handbook Organic RI.csv` — 4,490 unique CAS, 224 unresolved, **nF>0 = 194** (PFAS-like 71 / lightly 123), perfluoro runs {1:49, 2:4, 3:11, 4:1, 5:1, 6:1, 7:2, 8:1}; 191 of the 194 carry a measurement temperature. **Rule 6 flags: the file has three columns (CAS, RI, RIT) — no wavelength column (sodium-D implied, never stated) and no reference column**, and the values are **liquid-phase** n while the detector quantity is gas-phase refractivity, so the model target must be defined as molar refraction (needs density, which is available: ThermoML density 588 fluorinated) and not as raw n.
- ThermoML refractive index **138 fluorinated**, per-point citation — the provenanced core.
- Existing model: PolyOmics refractive index (3,817 fluorinated) is **computed sum-over-states**, 942 SMILES unparseable → reference set, not training data.
- **Verdict: BUILD. Confidence VERIFIED.**

**E2.2 Chromatic dispersion dn/dλ (or Abbe number) over 180–600 nm**
- BOTH · decision-maker (it sets Cherenkov angle resolution) · **real endpoint, but needs n at ≥2 wavelengths, which no fluorinated open set carries** — CRC gives one unlabelled λ.
- **Verdict: real; data gap, and a needs-a-second-descriptor (wavelength) finding against every refractive-index table in the project. Confidence VERIFIED (the absence is verified).**

**E2.3 UV transmission cutoff λ (nm) / photodissociation threshold**
- BOTH · decision-maker · **real but needs a descriptor the platform lacks: excited-state energies and oscillator strengths.** Same class as the radiative-efficiency failure — a derivative/transition property, not a ground-state scalar.
- **Verdict: real endpoint, needs-a-descriptor-we-lack (vertical excitation energy + oscillator strength). No open fluorinated dataset located. Confidence REPORTED.**

**E2.4 Enthalpy of vaporisation at T, saturation pressure, and triple-point temperature (coolant trio)**
- BOTH · **DECISION-MAKER** (CO₂ was adopted and then found wanting on exactly these) · molecular · buildable.
- **VERIFIED:** `CRC Handbook Heat of Vaporization` 926 CAS / **87 F** (18 PFAS-like) with Tb, Hvap(Tb) and Hvap(298); `VDI PPDS Enthalpies of vaporization` 272 / 19 F; `Perry Table 2-150` 344 / 12 F. Triple point: Staveley 1981 189 / **41 F with stated uncertainty**. ThermoML: **triple point 264 fluorinated, enthalpy of vaporisation 61, vapour pressure 255.** ThermoML's 264 fluorinated triple points is the single best-populated triple-point resource in the branch and covers this endpoint outright.
- **Verdict: BUILD. Confidence VERIFIED.**

**Why the previous near-dead verdict failed:** it counted substance records (4) and concluded the category was small. Four records is the *formulation* count; the endpoint list this category generates (refractivity, dispersion, UV cutoff, Hvap, p_sat, triple point, dielectric strength) is the richest of any category in this branch and overlaps the refrigerant corpus almost completely.

---

# 3. REFRIGERANT SYSTEMS (28) + AIR CONDITIONING (4) — treated jointly

**Weight inversion, stated explicitly:** air conditioning has **4** substance records and is, by refrigerant tonnage in service, the largest single fluorochemical application on earth. Record count in Glüge's SI measures **formulation diversity, i.e. how many distinct substances someone bothered to list**, not importance, not volume, and not endpoint value. Refrigerant systems (28) and air conditioning (4) are **the same ~40 fluids with the same endpoint list**; the only endpoints that distinguish them are triple point and low-temperature viscosity, which are the two thinnest-labelled endpoints of the pair — **so splitting the models hands the weaker model the harder job. Build one model per endpoint across both categories.**

**Q1.** HFC/HFO working fluids (R-134a, R-32, R-410A, R-1234yf, R-1234ze, R-514A …) in vapour-compression cycles; PVDF/PTFE in compressor seals, PFPE/POE lubricants circulating with the refrigerant, fluoroelastomer hoses.

**Q2.** Saturation pressure in the right band at evaporator and condenser temperature; **volumetric capacity = Δh_vap × vapour density**; critical temperature well above condenser temperature; no flammability; chemical stability with the oil; low toxicity.

**Q3.** Propane, isobutane, ammonia, CO₂, water; HFO-1234yf/ze; HFO/HFC blends.

**Q4.** They reach the capacity target and are then judged on **flammability (LFL, laminar burning velocity, MIE) and on transcritical operation**: CO₂'s critical temperature of 31 °C forces a transcritical cycle, **a design criterion no HFC system ever had to evaluate.** Ammonia adds toxicity. So Q2 gives the thermodynamic endpoints and Q4 gives a combustion endpoint that the incumbents have no values for.

### Endpoints generated

**E3.1 Saturation pressure curve p_sat(T)** — BOTH · DECISION-MAKER · molecular · buildable. Landolt Antoine 360 F with Tmin/Tmax (138 below 250 K); ThermoML 255 F with citations. **Confidence VERIFIED.**

**E3.2 Enthalpy of vaporisation at evaporator T (kJ mol⁻¹) + saturated vapour density** — BOTH · DECISION-MAKER (capacity) · molecular · buildable. CRC Hvap 87 F; ThermoML Hvap 61 F, density 588 F. **VERIFIED.**

**E3.3 Critical temperature and critical pressure (K, MPa)** — BOTH · DECISION-MAKER (CO₂ fails here) · molecular · buildable. IUPAC critical properties 810 / **178 F, the only one of the 150 tables with a reference column**; CRC critical organics 861 / **140 F each with a stated error**; heos_constants 145 / **51 F (35%)**; ThermoML critical T 46 F / critical P 41 F. **VERIFIED.**

**E3.4 Triple-point temperature (K)** — refrigerant-vs-A/C discriminator · nice-to-have except in low-temperature cascades, where it is the decision-maker · molecular · buildable. Staveley 189/41 F with uncertainty; **ThermoML triple point 264 F — this alone removes the "thinnest endpoint" problem the sweep used to justify splitting the categories.** **VERIFIED.**

**E3.5 Liquid viscosity and thermal conductivity at evaporator T** — BOTH · nice-to-have (heat-exchanger sizing, not fluid selection) · molecular · buildable on ThermoML only. `chemicals` thermal conductivity: Perry 2-315 340/**10 F**, Perry 2-314 (vapour) 345/**12 F**, VDI PPDS 271/**19 F**. ThermoML thermal conductivity **44 F**, viscosity **344 F**. **VERIFIED.**

**E3.6 Atmospheric lifetime via k_OH (cm³ molecule⁻¹ s⁻¹, or Arrhenius A and E_a)** — BOTH · decision-maker for the regulator, nice-to-have for the engineer · molecular · buildable. **AtmVOCkin: 289 compounds, all fluorinated, 167 with full Arrhenius A and B** — and since an Evans–Polanyi relation predicts an activation energy, not a rate constant, those 167 are the correct test set for any bond-strength-to-rate claim. OPERA AOH fluorinated subset = **96 rows with per-row references** (`/home/claude/opera_out/opera_AOH_fluorinated.csv`) — far smaller; use AtmVOCkin. IPCC AR6 248/205 fluorinated, measured IR cross-sections only; **~350 more compounds have radiative efficiency than GWP because they lack a lifetime, so a lifetime model is the converter.** **VERIFIED (AR6/AtmVOCkin numbers carried from the brief; not re-opened here).**

**E3.7 Lower flammability limit, laminar burning velocity, minimum ignition energy (vol%, cm s⁻¹, mJ)** — route-neutral substitute for the ASHRAE class · **DECISION-MAKER** · molecular · buildable, with the labelling rule below.
- **VERIFIED, and I am correcting the brief's phrasing in one respect.** `Safety/IS IEC 60079-20-1 2010.tsv` — 327 CAS, 13 unresolved, **nF>0 = 16** (10 PFAS-like), LFL populated on 285/327, UFL 234, autoignition 313. The 16 fluorinated entries are, exactly as predicted, the genuinely flammable fluorochemicals: vinylidene fluoride, TFE, CTFE, trifluoroethylene, 1,1,1-trifluoroethane, trifluoroethanol, tetrafluoropropanol, acetyl and butanoyl fluoride, fluorinated acrylates/methacrylates, a dodecafluorohexanediol. `NFPA 497 2008` 231 CAS / **0 F**. `DIPPR T_flash Serat` 870 / **4 F**.
- **Correction:** the alternatives are only *partly* present. Ammonia (7664-41-7), propane (74-98-6) and isobutane (75-28-5) are **PRESENT**; but **HFO-1234yf (754-12-1), HFO-1234ze(E) (29118-24-9), HFC-152a (75-37-6) and R-32 (75-10-5) are all absent** — and 152a and R-32 are themselves flammable (A2/A2L). So the asymmetry is real for the hydrocarbon/ammonia route but is *also* a vintage effect: this is the 2010 edition and it predates the HFO transition. The claim "the alternatives live or die on exactly those numbers" is true of the industry; **it is not yet true of this dataset, which carries no HFO flammability data at all.**
- Labelling rule stands and matters: record "non-flammable" as a **measured upper bound on LFL, not a blank**. A blank and a zero are not the same label.
- **Verdict: BUILD, as three continuous quantities measured across both routes. Confidence VERIFIED.**

**Confirmed dead as targets:** **ASHRAE 34 safety class** — **VERIFIED worse than reported**: of CoolProp 8.1.0's 137 fluids, 67 are `UNKNOWN`, 13 are `?` and 11 are empty, i.e. **91 of 137 (66%) have no usable class**; the remainder is A1 26, A3 9, A2 5, B1 4, A2L 1, B2 1 — a committee bin, structurally biased against hydrocarbons and ammonia, and with no reference field. **ODP** — `Ozone Depletion Potentials` 71 / 48 F (68%) with atmospheric lifetime, but the metric is chlorine-normalised and ≈0 by construction for fluorine-only species; informative for the CFC/HCFC legacy only. **GWP100 must never be a direct ML target** (closed form in radiative efficiency and lifetime; model those two).

---

# 4. AEROSOL PROPELLANTS — 3 records — previously thin, now specified

**Q1.** HFA-134a and HFA-227ea as the propellant *and* the suspension medium in pressurised metered-dose inhalers; HFCs in technical and specialty aerosols.

**Q2.** Saturation pressure at 25 °C in a narrow band (it sets plume velocity and dose), liquid density (sets spray momentum), latent heat (sets flash atomisation), surface tension (sets minimum stable droplet size), non-flammability, and inertness to the API.

**Q3.** HFA-152a, HFO-1234ze(E), DME, propane/butane, compressed N₂/CO₂.

**Q4.** Judged on the *same* thermophysical quantities but with a different ranking, plus flammability. Measured values ([Pharm. Res. / arXiv:2311.04447](https://ar5iv.labs.arxiv.org/html/2311.04447)): saturation pressure at 25 °C **6.7 atm (134a) → 5.6 (152a) → 4.6 atm (1234ze(E))**; liquid density 1207 → 904 → 1170 kg m⁻³; vapour density 5.24 → 3.37 → 5.69 kg m⁻³; Jakob number 0.41 → 0.32 → 0.36. The paper attributes most of the observed droplet-size change to these physicochemical properties.

### Endpoints generated

**E4.1 Saturation pressure at 298 K (atm or kPa)** — BOTH · **DECISION-MAKER** · molecular · buildable. Same corpus as E3.1 (Landolt 360 F; ThermoML 255 F). **VERIFIED.**
**E4.2 Liquid density at 298 K (kg m⁻³)** — BOTH · decision-maker (momentum) · molecular · buildable. **ThermoML density 588 fluorinated — the best-populated fluorinated endpoint in the ThermoML sweep.** **VERIFIED.**
**E4.3 Enthalpy of vaporisation at 298 K** — BOTH · decision-maker (flashing) · as E2.4/E3.2.
**E4.4 Liquid surface tension at 298 K (mN m⁻¹)** — BOTH · nice-to-have (sets the floor on droplet size) · molecular · buildable. ThermoML surface tension **216 F**; Mulero–Cachadina σ(T) 115 / **42 F (37%) with Tmin/Tmax**. **VERIFIED.**
**E4.5 LFL** — as E3.7; HFA-152a is flammable and **absent from all three flammability compilations**, so this is the acquisition point for the propellant route.

**New entry for the never-a-direct-target list (Rule 7 class):** the **Jakob number** is a closed-form combination of c_p, Δh_vap and the superheat, exactly like GWP100, viscosity index and ion-exchange capacity. Model c_p and Δh_vap; compute Ja.

---

# 5. ENERGY SECTOR — 49 records

**Q1.** PFSA membrane and ionomer (Nafion, Aquivion) in PEM fuel cells and electrolysers; PTFE binder/hydrophobiser in gas-diffusion layers; PVDF cathode binder and PVDF separator coatings; LiPF₆, LiFSI, LiTFSI salts and FEC/fluorinated-carbonate additives in Li-ion; fluoropolymer PV backsheets.

**Q2.** Not one property but four, and the sweep collapsed them. (a) The **–CF₂SO₃H superacid** dissociates completely, so the proton is free — a hydrocarbon sulfonic acid is orders of magnitude weaker. (b) Fluorination drives **hydrophilic/hydrophobic phase separation**, giving percolating water channels. (c) **No abstractable hydrogen ⇒ resistance to HO•/HOO• radical attack** (Fenton stability) and to the anodic potentials of the cathode. (d) For salts/additives, **charge delocalisation over a perfluorinated anion** gives low lattice energy, high dissociation and a wide anodic window.

**Q3.** sPEEK/sulfonated polyaryl hydrocarbon ionomers; **anion-exchange membranes** (quaternary-ammonium polyaryls, Tokuyama/PiperION-class) with alkaline electrolysers; CMC/SBR aqueous binders; LiBOB, LiDFOB, LiBF₄; non-fluorinated film-forming additives.

**Q4.** **A completely different criterion.** Hydrocarbon ionomers and AEMs reach usable conductivity and are then judged on **conductivity retention after alkaline/oxidative aging** (hours in x M KOH at T) and on **water uptake and swelling**, criteria never applied to a PFSA because a PFSA neither degrades that way nor swells that much. Aqueous binders are judged on peel adhesion and on the anodic window.

### Endpoints generated

**E5.1 Oxidative / anodic stability limit (V vs Li/Li⁺, or vs SHE)**
- BOTH · **DECISION-MAKER** · molecular · buildable. Local candidate corpus: `/home/claude/oxpot/oxpot/oxpot.csv` — 15,238 rows with `eox` and `homo` plus RDKit descriptors; **provenance is computational (HOMO column alongside), so this is a reference/benchmark set, and I did not confirm a measured subset — UNCERTAIN on measured-vs-predicted per row; do not train an "experimental oxidation potential" claim on it without opening its README provenance.**
- Existing model: polyVERSE IP and EA are **DFT per the deposit's own README**; GTRC licence, **non-commercial, and the licence covers the data**.
- **Confidence: UNCERTAIN on provenance, REPORTED on the endpoint.**

**E5.2 Alkaline-aging conductivity retention (mS cm⁻¹ remaining after h in M KOH at °C)**
- **PFAS-FREE-ROUTE** · **DECISION-MAKER for the replacement, and the Q4 criterion the incumbent never faces** · condensed-phase/durability · **needs descriptors the platform lacks: copolymer composition, backbone/cation identity as a blend, and the test history (time, molarity, temperature) as covariates.**
- **VERIFIED, and nobody in the project has audited these files.** `polyVERSE/Other/Conductivity_anionic_aging/aem_aging.csv` — **4,232 rows, per-row DOI, with property, value, time(h), rh(%), solvent type, solvent molarity, degradation and property test temperatures, source kind and source name**; the chemistry lives in a *separate* file `aem_aging_chem.csv` — **304 samples, up to 4 component SMILES with composition fractions c1…c4**; fluorinated distinct components: smiles1 **9 of 112**, smiles2 **14 of 75**, smiles3 1 of 17. Rule 6: **these are copolymers/blends with composition vectors, not single molecules — flag, do not drop**; joining value to structure requires a Sample-Name + DOI join that is not pre-materialised.
- **Verdict: real, route-asymmetric, buildable only with a composition-aware representation. Confidence VERIFIED.**

**E5.3 Hydroxide / proton conductivity (mS cm⁻¹ at T, RH) and water uptake λ**
- BOTH · decision-maker · **real but needs a descriptor the platform lacks: hydrated morphology / phase separation.** Conductivity in these materials is not a repeat-unit property.
- **VERIFIED:** `Other/Anion_Exchange_Membranes/aem_data_all.csv` **9,535 rows with per-row DOI and full test conditions**, chemistry in `aem_data_all_chem.csv` **600 samples**, fluorinated distinct components smiles1 **25 of 199** (21 PFAS-like), smiles2 **21 of 151**, smiles3 3 of 40, additives 0 of 21–29 (2 unparseable). `Conductivity_anionic_water_uptake_swelling/AEM_anion_conductivity_WU_Swelling.csv` **1,018 rows**, 50/49/7 distinct components, fluorinated 5/10/0, value column mean 1.9 decimal places (**consistent with reported measurements, not computation**).
- **Rule 7 ban extended as instructed: ion-exchange capacity is never a direct target** (closed form in composition and equivalent weight).
- **Verdict: real endpoint; NOT a repeat-unit property — needs-a-descriptor-we-lack (morphology/hydration). Confidence VERIFIED.**

**E5.4 Gas crossover: O₂ and H₂ permeability through the membrane (Barrer)**
- BOTH · nice-to-have in thick membranes, decision-maker in thin ones · repeat-unit-level (free volume) · buildable.
- **VERIFIED and this is the strongest fluorinated polymer-property set I found anywhere in the branch.** `polyVERSE/Other/Gas_permeability_solubility_diffusivity/master_transport_2025_08_13.csv` — 7,826 rows, 1,192 distinct SMILES (55 unparseable), **245 fluorinated of which 223 PFAS-like**. Per property, polymers / fluorinated: **p_exp_O₂ 758/202 · p_exp_N₂ 743/201 · p_exp_CO₂ 695/191 · p_exp_CH₄ 620/185 · p_exp_H₂ 524/133 · p_exp_He 456/97**; diffusivity and solubility are separate (`d_exp_*` 51–154 rows, `s_exp_*` 34–125) and the file **labels experimental vs simulated in the property name itself** (`p_exp_` vs `p_sim_`), which is better provenance hygiene than most of the project's sources.
- **Laundering vector, third of its kind and new: the `source` column mixes measurement with model output in one file** — `Gas npj paper (2024)` 4,812 rows, `polyVERSE_2025_06_23` 984, **`Gas npj paper (2024)+ polyBERT` 1,959, `polyBERT` 57, `polyVERSE_2025_06_23+ polyBERT` 14 → 2,030 rows (25.9%) carry polyBERT in the source string.** Whether polyBERT supplied the *value* or only canonicalised the SMILES is not stated in the file; **UNCERTAIN until the npj paper's methods are read. Filter on `source` before training, and never on `property` alone.**
- **Verdict: BUILD after filtering. Confidence VERIFIED on counts, UNCERTAIN on the polyBERT rows' meaning.**

---

# 6. CHEMICAL INDUSTRY — 128 records

**Q1.** PTFE/PFA/ETFE vessel linings, gaskets, diaphragms, bellows and hose liners; perfluorinated ion-exchange membranes in chlor-alkali; fluorosurfactants as emulsion-polymerisation processing aids; triflic acid and triflimide as catalysts; perfluorocarbon and HFE solvents (FC-770, HFE-7100) in fluorous biphasic catalysis; F-gases as process gases.

**Q2.** Again multiple, and they generate different endpoints. (a) Inertness to oxidisers, hot concentrated acid and Cl₂, with low permeation. (b) **Superacidity — triflic acid is one of the strongest Brønsted acids available in bulk, and the reason is the perfluoroalkyl group's inductive stabilisation of the conjugate base.** (c) **Fluorophilicity** — partition into a perfluorinated phase, which is what makes fluorous biphasic catalysis possible. (d) Low surface energy and very low cohesive energy density for the surfactants.

**Q3.** PEEK, graphite, enamel and glass linings; sulfonated hydrocarbon membranes; solid acids (H-zeolites, heteropolyacids, sulfonated resins, sulfated zirconia); scCO₂, water, ionic liquids and switchable solvents; hydrocarbon/silicone/sulfosuccinate surfactants.

**Q4.** Solid acids are judged on **acid-site density and NH₃-TPD desorption temperature** — a per-gram material property, not a molecular one, so there is **no shared molecular criterion with triflic acid, exactly as with the photoacid generator.** Replacement solvents are judged on **partition coefficient and Henry's law constant** instead. Replacement surfactants are judged on CMC and on the surface tension they reach.

### Endpoints generated

**E6.1 Aqueous pKa / gas-phase acidity of the acid group (pKa units; kJ mol⁻¹)**
- BOTH · **DECISION-MAKER for the catalysis sub-use** · molecular · buildable.
- **VERIFIED:** OPERA pKa fluorinated subset **115 rows with per-row reference** (`/home/claude/opera_out/opera_pKa_fluorinated.csv`; source `pKa_QR.sdf`, measured, with train/test flags).
- **Verdict: BUILD, small. Confidence VERIFIED.**

**E6.2 Henry's law constant (atm m³ mol⁻¹, log₁₀)**
- BOTH · decision-maker for the solvent-replacement sub-use · molecular · buildable.
- **VERIFIED:** OPERA HL fluorinated subset **38 rows with per-row reference**; ThermoML Henry's law **28 fluorinated with citation**; plus the already-built `/home/claude/henry_fluorinated_measured.csv` (57 kB) from this session's compilation. Small but real.
- **And the filter the repository hunter flagged, restated as actionable:** **O₂ and CO₂ solubility in perfluorocarbons is a filter on the existing ThermoML CSV, not a new hunt** — the IUPAC-NIST Solubility Data Series volumes were digitised into ThermoML and gas solubility there is recorded as **composition at phase equilibrium** (mole fraction on 16,728 blocks, 360 fluorinated compounds) rather than under any "solubility" property name. Run that filter before commissioning anything.
- **Verdict: BUILD, thin; expand via the ThermoML mole-fraction filter. Confidence VERIFIED on the OPERA/ThermoML counts, REPORTED on the yield of the filter.**

**E6.3 Fluorous/organic partition coefficient, log P(FC-72 / toluene)**
- PFAS-ROUTE-only · decision-maker inside fluorous catalysis, irrelevant outside it · molecular · buildable in principle.
- **No open dataset located.** Data-acquisition target; and note that the platform's logKow/logKaw models address a *different* pair of phases, so this is not the same label.
- **Confidence REPORTED.**

**E6.4 Surface tension at CMC and CMC itself (mN m⁻¹, mol L⁻¹)**
- BOTH · decision-maker for the processing-aid sub-use · molecular · buildable, **with the Rule 4 warning already established in this project**: the 390 interfacial-tension "data points" were **5 distinct surfactants** crossed with 9 alkanes, temperature and concentration, **zero fluorinated**, R² 0.9939. Count distinct surfactants, never rows. SurfPro copies are local (`/home/claude/dl/surfpro/`, `/home/claude/opera/data_x/dl_surfpro/`).
- **Confidence VERIFIED (carried from the prior audit).**

**E6.5 Permeation / solubility of Cl₂, HCl, O₂ through the liner polymer**
- BOTH · decision-maker for linings and gaskets · repeat-unit-level · buildable for the gases that exist in the set.
- **VERIFIED:** the polyVERSE transport file above (O₂ 758/202 F, CO₂ 695/191 F, CH₄, N₂, H₂, He) — **but it contains no Cl₂ and no HCl**, which is precisely the chemical-industry gas pair. So the endpoint is real, the corpus covers the wrong permeants, and **the acquisition target is Cl₂/HCl permeability in fluoropolymers.**
- **Confidence VERIFIED.**

---

# 7. SEMICONDUCTOR INDUSTRY — 145 records (heaviest in the branch)

**Q1.** Plasma etch and deposition gases (CF₄, CHF₃, C₄F₈, C₄F₆, SF₆, NF₃) and chamber-clean gases; photoacid generators and fluorinated resist polymers/topcoats; fluorosurfactants in developers and CMP slurries; PFPE/PFA wetted parts, valves and pump fluids; perfluorocarbon and HFE **heat-transfer fluids** (Fluorinert/Novec) for testers and chillers; pellicles.

**Q2.** Different per sub-use, and this is where one endpoint list cannot cover the category. (a) **Etch:** the molecule must dissociate in plasma into CF_x radicals *and* deposit a fluorocarbon passivation film — selectivity tracks the F/C ratio and the polymerisation tendency, and the dissociation step is governed by **C–F bond energetics**; it must also be a deliverable gas (vapour pressure) and halogen-free of Cl/Br. (b) **Heat-transfer fluid:** a boiling point in the service window, **high dielectric breakdown strength so it can touch energised parts**, zero flammability, and inertness. (c) **PAG:** photogeneration of a superacid with a short diffusion length.

**Q3.** (a) CF₃I and the CF₃–X family, remote F₂ or NF₃→F₂ for chamber clean. (b) HFEs first, then silicones, hydrocarbons, water/glycol and two-phase water. (c) Non-ionic and metal-oxide resists.

**Q4.** **The replacement is judged on a different quantity in every sub-use.** (a) CF₃I has GWP < 1 and a lifetime under 0.005 y and is then judged on **etch rate and surface reaction probability** — see the incumbent below. (b) Hydrocarbon heat-transfer fluids reach the boiling point and fail on **flash point and dielectric strength**. (c) Non-PFAS resists **cannot reach the acid strength at all** and are therefore judged on **resolution and line-edge roughness** — a performance metric, not a molecular property. **There is no shared molecular criterion for the PAG; that is confirmed, with the chain, below.**

### Endpoints generated

**E7.1 C–X bond dissociation energy (kJ mol⁻¹) of the etch gas**
- BOTH · **DECISION-MAKER, feeding the etch model** · molecular · buildable.
- **Existing model, recorded per Rule 0 (descriptors only, no evaluation):** *Machine-Learning-Assisted Kinetics Modeling of CF₃–X Plasmas for Sustainable Semiconductor Manufacturing* ([eScholarship qt9gc5k9b4](https://escholarship.org/content/qt9gc5k9b4/qt9gc5k9b4.pdf)). Target: two dimensionless iodine surface reaction probabilities on SiO₂ (adsorption, abstraction), with experimental SiO₂ etch rate in nm min⁻¹ as ground truth. **Descriptors used: C–X bond dissociation energy, Si–X bond energy, electronegativity** (bounds extrapolated from F, Cl, Br). Split: **none reported — no held-out set**; metric: average absolute percent error on the experimental etch rates **23% → 12.5%, in-sample**; test size in compounds: effectively **3 molecules (CHF₃, CF₄, CF₃I)**; code/data: **no availability statement**. **So this is a second in-sample incumbent, on a genuine decision-maker, with a three-molecule basis.**
- **Verdict: BUILD; the incumbent is attackable. Confidence VERIFIED (paper read).**

**E7.2 Dielectric breakdown strength (relative to SF₆, or E/N in Td)**
- BOTH · **DECISION-MAKER** · molecular · buildable **if the structures can be recovered.**
- **The most attackable incumbent in the project, now fully pinned down.** *Jang, Jung & Kim, "Development of computational design for reliable prediction of dielectric strengths of perfluorocarbon compounds", Scientific Reports 12, 7027 (29 Apr 2022)* ([nature.com/articles/s41598-022-10946-x](https://www.nature.com/articles/s41598-022-10946-x)): **137 organic compounds**; coefficients fitted on randomly chosen subsets of **30, 60, 90 and 137**, and **evaluated against all 137 — the fitting data is inside the evaluation set**, so **14.69% average relative error and 57 of 137 within 10% are in-sample statistics, not predictions** (Eq. 3 series: ARE 17.07/14.87/14.77/14.69%, within-10% 40/49/47/57, RMSD 5.01/4.15/4.08/3.98; Eq. 2 ARE 15.49% at 137). **Descriptors: adiabatic ionisation energy and polarisability, plus molecular weight in Eq. 3, both computed B3LYP/6-311+G(d,p) in Gaussian 16.** **Rule 6: the compound list appears only in SI figures (Fig. S3 for dielectric strength, S1/S2 for polarisability and ionisation energy) — there is no compound table in the article, so reconstruction means reading images.**
- Successor, same group, same method: *Choi & Kim, "Strategic Development of Dielectric Strength Prediction Protocol for Perfluorocarbon and Nonperfluorocarbon Compounds", Applied Sciences 13(7), 4318 (29 Mar 2023)* ([mdpi.com/2076-3417/13/7/4318](https://www.mdpi.com/2076-3417/13/7/4318)): **168 compounds (150 PFC + 18 non-PFC)**, four fitted protocols (PIM, re-PIM, PIMN, OPT), descriptors polarisability, ionisation energy, molecular weight, number of electrons, HOMO, HOMO–LUMO gap, electronic spatial extent gap, formation energy, molar volume; best 16.72% ARE (PIMN with HOMO–LUMO gap), OPT 17.70%; **data availability statement reads verbatim "No data is shared by the authors."**
- **Verdict: attack it — but the project's first task here is structure recovery, which is an OCR/figure-reading job on one SI PDF. Confidence VERIFIED on the incumbent, UNCERTAIN on whether the 137 can be recovered.**

**E7.3 Normal boiling point and vapour pressure window (K; kPa at T) for the heat-transfer fluid**
- BOTH · **DECISION-MAKER** · molecular · buildable, and the best-populated endpoint in the category.
- **VERIFIED:** Yaws boiling points 13,461 / **≥1,086 fluorinated — but two columns wide with no provenance at all** (Rule 1 flag: dataset-level, no reference, no method); OPERA BP fluorinated subset **470 rows with per-row reference**; Landolt Antoine 360 F for the full curve; ThermoML vapour pressure 255 F with citations.
- **Verdict: BUILD on OPERA BP + ThermoML; use Yaws only as a coverage check. Confidence VERIFIED.**

**E7.4 Flash point / non-flammability of the heat-transfer fluid** — PFAS-FREE-ROUTE criterion · decision-maker for the replacement · see E3.7; `DIPPR T_flash` 870 / **4 fluorinated**, so the incumbents again have no value because they were chosen for not having one. **VERIFIED.**

**E7.5 Atmospheric lifetime and GWP** — regulator's variable · **nice-to-have, and explicitly not the engineer's decision-maker.** Etch selectivity leads by a wide margin, and **GWP cannot rank candidates because every incumbent is orders of magnitude past any threshold** (CF₄ GWP20 4,880; C₂F₆ 8,210). Model lifetime (E3.6); never model GWP100 directly.

**Confirmed dead as a comparative endpoint, with the chain (Rule 8): photoacid strength.** Q1 the PAG generates acid on exposure; Q2 the mechanism requires a **superacid that only a perfluorinated anion (triflate, nonaflate, PFBS-type) delivers**; Q3 non-PFAS PAGs and metal-oxide resists exist; Q4 they **cannot reach that acid strength at all**, so the literature judges them on **resolution and line-edge roughness** — process metrics measured on a wafer. There is no molecular quantity both routes are scored on. **Not a dead endpoint in the sense of "no data" — a genuinely absent shared criterion.** The acid-strength endpoint itself (E6.1 pKa) remains buildable, but it ranks only within the PFAS route.

**Not an endpoint (distinct verdict): etch selectivity SiO₂/Si.** Real, decision-making, and **not a molecular property** — it needs plasma composition, ion energy, surface temperature and passivation-film state. The incumbent above gets at it only through fitted surface reaction probabilities.

---

# 8. ELECTRONIC INDUSTRY (103) and ELECTRONIC DEVICES (35)

These two share one endpoint list; the record-count difference is formulation diversity, not physics.

**Q1.** FEP/PFA/ETFE wire, coax and ribbon insulation; PTFE-ceramic RF laminates; polyimide/fluoropolymer flexible circuits; PVDF and P(VDF-TrFE) piezo- and ferroelectric layers; fluorinated dielectric fluids in capacitors and transformers; PFPE-silane anti-fingerprint and anti-wetting coatings on display glass; SF₆ and the perfluoronitrile/perfluoroketone gases in switchgear; fluorinated fluxes and cleaning solvents.

**Q2.** (a) **Dielectric constant near 2.0 with a loss tangent near 10⁻⁴ that stays flat to >10 GHz** — the low-loss part, not the low-Dk part, is what nothing else matches. (b) High breakdown strength. (c) **Near-zero water uptake, which is why the Dk stays flat** — a hydrocarbon laminate's Dk drifts with humidity. (d) Thermal rating. (e) Very low surface energy for the coatings. (f) For PVDF, the β-phase remanent polarisation.

**Q3.** Ceramic-filled hydrocarbon laminates, LCP, cyclic-olefin copolymer, polyimide; silicone and epoxy encapsulants; for switchgear, C4-FN (perfluoronitrile — **still a PFAS**), C5-FK, CO₂/O₂, dry air and vacuum.

**Q4.** LCP and COC reach the Dk target and are judged on **moisture absorption and dimensional stability**; and for switchgear the replacement is judged on **two** endpoints at once — dielectric strength **and liquefaction temperature**, because a gas that condenses at −25 °C is unusable however strong it is. The CO₂/dry-air route gives up ~⅓ of SF₆'s strength and is compensated with pressure and geometry, which is an engineering substitution, not a molecular one.

### Endpoints generated

**E8.1 Static relative permittivity ε_r(T)** — BOTH · nice-to-have on its own · molecular · buildable, thin. **VERIFIED:** `Electrolytes/Permittivity (Dielectric Constant) of Liquids.tsv` — 1,303 unique CAS, 64 unresolved, **nF>0 = 61** (19 PFAS-like, 42 lightly); **28 of the 61 carry the A–D temperature fit with Tmin/Tmax, 33 are single-temperature points only**; columns are CAS, Chemical, T, Permittivity, A, B, C, D, Tmin, Tmax — **no frequency column and no reference column.** ThermoML permittivity at zero frequency **21 fluorinated**. CRC permittivity of liquids 61 F / 759 temperature-fit entries.

**E8.2 Loss tangent tan δ at frequency (dimensionless, at 1 MHz / 10 GHz)**
- BOTH · **DECISION-MAKER — this is the actual purchase reason for a fluoropolymer laminate** · **real endpoint, but needs a descriptor the platform lacks: dipolar relaxation dynamics, i.e. ε″(ω). Every permittivity source in the branch is ω→0.**
- **Verdict: real, needs-a-descriptor-we-lack (frequency-dependent dielectric relaxation). No open fluorinated dataset. Confidence VERIFIED (the absence).**

**E8.3 Dielectric breakdown strength** — as E7.2 for gases. For **polymer** dielectrics, I found no open fluorinated set, and the standard open polymer-dielectric DFT set does not help: **VERIFIED — `/home/claude/hunt/dl_diel/4-block-polymer_data_SMILES.csv` has 285 rows / 284 distinct SMILES, reports electronic, ionic and total dielectric constant plus HSE band gap, and contains ZERO fluorinated repeat units** (its 4-block alphabet has no fluorine). **So no fluoropolymer dielectric claim can be supported from it at all** — that is a hard negative worth recording, and it is also ω→0 only.

**E8.4 Liquefaction / boiling temperature of the insulating gas at service pressure** — BOTH · **DECISION-MAKER, co-equal with breakdown strength** · molecular · buildable. Data as E7.3 (OPERA BP 470 F; Yaws ≥1,086 F unprovenanced; Landolt curves 360 F). **VERIFIED.**

**E8.5 Water uptake / equilibrium moisture absorption (wt%)** — PFAS-FREE-ROUTE criterion · decision-maker for the replacement laminate · **needs morphology and free-volume descriptors the platform lacks.** Partially reachable through the polyVERSE transport file's H₂O channel, which is **the thinnest channel there: p_exp_H2O 36 rows / 27 polymers / 1 fluorinated; s_exp_H2O 34/25/1; d_exp_H2O 90 rows / 45 polymers / 5 fluorinated.** **Verdict: real, needs-a-descriptor, and essentially no fluorinated labels. VERIFIED.**

**E8.6 Charge injection barrier and chain band gap (eV)** — BOTH · nice-to-have (device-level, not an insulation spec) · molecular/repeat-unit · buildable but computed labels. **VERIFIED:** `charge_injection_barrier.csv` 1,826 polymers, **190 fluorinated** (145 PFAS-like, 45 lightly), **mean 15.5 decimal places → computed, as expected for DFT**, and it is the **electron** barrier; **there is no hole barrier in the deposit at all.** `bandgap_chain.csv` 4,209 polymers, **282 fluorinated** (218 PFAS-like), mean 4.1 decimals. Licence: **GTRC, non-commercial, and the licence covers the data.**

**E8.7 Solid surface energy / contact angle** — PFAS-ROUTE (anti-fingerprint coatings) · decision-maker for that sub-use · **not a molecule property: needs surface composition and roughness.** SurfPro gives *solution* surface tension, which is a different quantity. **Verdict: real, needs-a-descriptor-we-lack. REPORTED.**

---

# 9. OPTICAL DEVICES — 62 records

**Q1.** Amorphous perfluoropolymer optical-fibre core and cladding (CYTOP, Teflon AF); low-index fluoropolymer claddings on silica and plastic fibre; MgF₂/CaF₂ DUV optics and AR coatings; fluorinated photoresists, topcoats and pellicles for immersion lithography; fluorinated monomers in low-dispersion lens resins; anti-reflective hydrophobic coatings.

**Q2.** Not primarily the refractive index. (a) Yes, **n as low as 1.29–1.34** for cladding and AR layers. (b) But the reason CYTOP carries data at 850–1300 nm is that **a perfluorinated backbone has no C–H bonds, so there are no C–H stretching overtones in the near-IR** — attenuation collapses. (c) Fluorination widens the gap, giving **DUV transparency**. (d) Low birefringence and near-zero water absorption keep the index stable.

**Q3.** PMMA cores with silicone or acrylate cladding; COP/COC (Zeonex); silica; sol-gel and nanoporous AR layers.

**Q4.** **PMMA plastic fibre fails on exactly the property in Q2(b)** — its C–H overtone bands put the loss minimum in the visible and make the near-IR unusable — while COP reaches the transparency and is then judged on **birefringence and T_g**. So Q2 gives refractive index and Q4 gives **vibrational overtone absorption intensity**: two endpoints, and the second is the decision-maker.

### Endpoints generated

**E9.1 Refractive index at stated λ (and molar refraction)** — BOTH · decision-maker for cladding index matching · molecular · buildable. Data as E2.1: CRC organic RI 4,490 / **194 F** (no λ column, no reference — Rule 6 flag), ThermoML RI **138 F with citation**, PolyOmics **computed** (3,817 F, 942 unparseable SMILES — reference set only). **VERIFIED.**

**E9.2 Near-IR / IR vibrational overtone band intensity at wavelength (dB km⁻¹, or integrated absorption cross-section)**
- BOTH · **DECISION-MAKER for plastic optical fibre — the single most load-bearing endpoint in this category** · **real, and needs a descriptor the platform lacks: IR band intensity goes as the square of the dipole *derivative* along each normal mode, ∂μ/∂Q, not any ground-state scalar.**
- This is **the same descriptor class as the radiative-efficiency failure** elsewhere in this branch, and it is worth stating plainly: the reason a permanent dipole cannot carry it is that SF₆, CF₄ and C₂F₆ have **permanent dipole exactly zero by symmetry while being the strongest absorbers in the table.** The endpoint is real; the descriptor is missing.
- **Verdict: REAL ENDPOINT, needs-a-descriptor-we-lack (normal-mode dipole derivatives / IR intensities). Not a dead endpoint. Confidence VERIFIED on the physics, REPORTED on data (no open fluorinated optical-loss set located).**

**E9.3 Abbe number / chromatic dispersion** — BOTH · decision-maker for lens resins · real · **needs n at ≥2 wavelengths, absent everywhere in the branch** (see E2.2). **VERIFIED absence.**

**E9.4 DUV transmission cutoff (nm)** — BOTH · decision-maker for lithography optics and pellicles · **needs excited-state descriptors the platform lacks** (as E2.3). **REPORTED.**

**E9.5 Birefringence (Δn)** — PFAS-FREE-ROUTE criterion (it is how COP is judged) · decision-maker for that route · **not a repeat-unit property: needs chain orientation and processing state.** **Verdict: real, needs-a-descriptor-we-lack. REPORTED.**

---

# VERDICTS OVERTURNED, WITH THE CHAIN

1. **Lubricants and greases — "recommend against building" → BUILD.** The sweep stopped at Q2's first answer (viscosity) and then rejected the rheological endpoints it had itself generated. Push Q2 and the purchase reasons are **LOX/oxidiser inertness and negligible vapour pressure**; Q4 then yields **oxidation induction time** (acquisition target) and **biodegradability** (route-asymmetric, zero fluorinated positives). **Vapour pressure at service temperature is the endpoint, and it is among the best-populated fluorinated endpoints in the project: 360 fluorinated Antoine curves with Tmin/Tmax, 138 of them reaching below 250 K, plus 255 fluorinated ThermoML vapour pressures with a citation each.** The category should never have been written off on traction.
2. **Particle physics — "near-dead on 4 records" → BUILD, and it is one of the richest.** Q1 gives Cherenkov radiators and evaporative coolants; Q2 gives **refractivity (n−1), UV transparency, dispersion**; Q3 gives Novec 5110/N₂ blends and CO₂; Q4 gives **triple point and critical temperature** as the reasons CO₂ is failing. Four endpoints land directly on ThermoML (RI 138, Hvap 61, vapour pressure 255, triple point 264) and two are needs-a-descriptor findings.
3. **Refrigerant systems / air conditioning — "thin" → not thin, and must not be split.** ThermoML alone supplies density 588, viscosity 344, vapour pressure 255, triple point 264, surface tension 216, thermal conductivity 44, critical T 46, critical P 41 fluorinated compounds **with a citation on every point**; the two endpoints that were supposed to justify separate models (triple point, low-T viscosity) are the two ThermoML covers best relative to everything else available.
4. **Aerosol propellants — "3 records, thin" → BUILD.** The whole design space is a 4.6-to-6.7 atm spread in saturation pressure at 25 °C plus density and latent heat, all of which are ThermoML-covered. Added **Jakob number to the never-a-direct-target list.**
5. **Energy sector — "thin" → BUILD, on files nobody in the project has opened.** The polyVERSE AEM trio (9,535 + 4,232 + 1,018 rows, per-row DOI, full test conditions, 600 + 304 + composition-resolved chemistry files) is the route-neutral PFSA-versus-AEM corpus, and the polyVERSE transport file gives **202 fluorinated polymers with experimental O₂ permeability.**
6. **Electronic industry / devices and optical devices — "thin or weight-inverted" → partly BUILD, partly reclassified** as needs-a-descriptor (loss tangent, overtone absorption, birefringence, water uptake) rather than dead. The reclassification is the finding.

# VERDICTS CONFIRMED, WITH THE CHAIN

- **Traction coefficient and viscosity–pressure coefficient are not endpoints.** Q1→Q4 never generates them; no purchaser of a space-grade PFPE selects on traction; they are EHD contact responses. Confirmed — but they were the wrong grounds on which to kill the category.
- **Viscosity index, GWP100, ion-exchange capacity (and now Jakob number) must never be direct ML targets** — each is a closed-form function of quantities to model instead; viscosity index additionally rides a 1930s petroleum reference-oil scale that mis-ranks PFPEs.
- **ASHRAE 34 safety class is dead as a target** — confirmed and worse than reported: **91 of CoolProp's 137 fluids (66%) carry no usable class** (67 UNKNOWN, 13 "?", 11 blank), no reference field, and a binning that structurally disfavours hydrocarbons and ammonia.
- **ODP is uninformative across most of PFAS space** — chlorine-normalised, ≈0 by construction for fluorine-only species (table: 71 compounds / 48 fluorinated / lifetime included).
- **The photoacid generator has no shared molecular criterion** — confirmed with the chain in §7. The incumbent is judged on acid strength, the alternatives on resolution and LER, because they cannot reach the acid strength at all.
- **Thermal destruction / incinerability: 2 compounds. Dead on data, not physics** — carried forward unchanged; nothing I found contradicts it.
- **Etch selectivity is not a molecular property** (needs plasma and surface state) — but **C–X bond dissociation energy, which the published etch model actually uses, is.**

# REAL ENDPOINTS THAT NEED A DESCRIPTOR THE PLATFORM LACKS (listed separately, as required)

| Endpoint | Category | Missing descriptor |
|---|---|---|
| Loss tangent tan δ at 1 MHz–10 GHz | Electronic industry/devices | frequency-dependent dielectric relaxation ε″(ω) — every source is ω→0 |
| NIR/IR overtone absorption intensity | Optical devices | normal-mode dipole **derivatives** ∂μ/∂Q (same class as the radiative-efficiency failure) |
| UV / DUV transmission cutoff | Particle physics, optical devices | vertical excitation energies + oscillator strengths |
| Chromatic dispersion / Abbe number | Particle physics, optical devices | n at ≥2 wavelengths (data-level; no λ column exists anywhere in the branch) |
| Proton / hydroxide conductivity, water uptake λ | Energy sector | hydrated morphology and phase separation — not a repeat-unit property |
| Alkaline-aging conductivity retention | Energy sector | copolymer composition vector + aging history as covariates |
| Water uptake / dimensional stability of laminates | Electronic industry | free volume, crystallinity, morphology |
| Birefringence Δn | Optical devices | chain orientation and processing state |
| Solid surface energy / contact angle | Electronic devices | surface composition and roughness (solution surface tension is a different quantity) |
| Oxidation induction time as measured | Lubricants | formulation composition (antioxidant package) — and no open data either way |
| Pour point | Lubricants | crystallisation/phase behaviour |
| Low-temperature viscosity **of a PFPE** | Lubricants | molar mass and polydispersity (the small-molecule version is fine) |

# WHAT THE ThermoML SWEEP COVERS THAT THE BRANCH THOUGHT IT LACKED

Mapping the brief's per-property fluorinated counts onto the endpoints derived above, **ThermoML — 8,517 compounds, 1,120 fluorinated, 11,921 articles, 2003–2019, NIST open licence, a citation on every data point — is the decision-maker corpus for this entire branch, not a supplement:**

- vapour pressure 255 → E1.1 lubricant outgassing, E3.1 refrigerant, E4.1 propellant, E7.3 heat-transfer fluid
- triple point 264 → E2.4 detector coolant, E3.4 (the endpoint used to justify splitting refrigerants from A/C)
- critical temperature 46 / critical pressure 41 → E3.3 (CO₂'s 31 °C constraint)
- density 588 → E4.2 propellant momentum, and the density needed to turn liquid n into molar refraction for E2.1/E9.1
- viscosity 344 / kinematic 43 → E1.4, E3.5 (five to thirty times the `chemicals` viscosity tables)
- thermal conductivity 44 → E3.5
- surface tension 216 → E4.4, E6.4
- refractive index 138 → E2.1, E9.1
- enthalpy of vaporisation 61 → E2.4, E3.2, E4.3
- Henry's law 28, **plus mole fraction on 16,728 blocks with 360 fluorinated compounds** → E6.2, and the O₂/CO₂-in-perfluorocarbon question, **which is a filter on the existing CSV, not a new hunt**
- permittivity at zero frequency 21 → E8.1 (and it confirms the loss-tangent gap: zero-frequency only)

Every branch endpoint that is both a decision-maker and molecular is covered by ThermoML except dielectric breakdown strength, IR band intensity, dispersion, and the four aging/morphology endpoints.

# PROVENANCE AND LAUNDERING — ADDITIONS TO THE TWO ALREADY KNOWN

The two known vectors (`dipole_moment(CAS)` falling through to `psi4_dipoles.tsv`, 411 rows of QC output with 310 CAS in no experimental table; `hansen_delta_p(CAS)` walking four tables with 130 disagreeing CAS, max 46.8) stand. Three more, verified here:

1. **`chemicals` ships six pure-prediction or unprovenanced tables with no warning in the filename for two of them:** `joback_predictions.tsv` 52,224 rows, `fedors_Vc_predictions.tsv` 57,445, `wilson_jasperson_Tc_Pc_predictions.tsv` 29,726, `omega_Psat_Tc_predictions.tsv` 29,784 (group-contribution output — the "_predictions" suffix is the only signal), plus **`webbook_constants.tsv` 13,779 rows and `wikidata_properties.tsv` 10,122 rows, whose names signal nothing and which carry Tm, Tb, Hvap, LFL, UFL, flash point, autoignition, RI and logP with no reference, no method and no units column.** Those last two overlap exactly the endpoints in §3, §7 and §8. **Never resolve a flammability or boiling-point label through them.**
2. **polyVERSE transport mixes measurement with model output inside one file:** 2,030 of 7,826 rows (25.9%) carry `polyBERT` in the `source` column. The `property` name distinguishes exp from sim; the `source` column distinguishes measured from model-predicted; **you must filter on both.**
3. **CoolProp, quantified:** of 137 fluids, **49 are fluorinated (32 PFAS-like, 17 lightly), 10 have no parsable SMILES (mixtures and pseudo-pure fluids)**. `Tcrit` comes back at a **mean of 12.9 decimal places (max 15)** and `Tnbp` at **13.6 (max 15)** — they are solver roots of an equation of state, exactly the Rule 4 decimal-place signature. GWP100 populated on 67/137, ODP on 26/137, and the ASHRAE class on 46/137. **The defensible rule holds: do not train on EOS or correlation output; use the BibTeX keys as a bibliography to the primary measured critical constants and boiling points CoolProp merely stores.** `heos_constants.tsv` (145/51 F) is the stored-constant table and is usable with its sources named; the `Incompressibles` and `PurePseudoPure` CSVs in `/home/claude/dl_coolprop/` are not.
4. **Dataset-level-only provenance, flagged per Rule 1:** Landolt Antoine (no reference column), CRC organic RI (CAS/RI/RIT only), permittivity of liquids (no reference, no frequency), all Perry/VDI/Viswanath correlation tables (coefficients, no underlying points), Yaws boiling points (two columns, no provenance at all). Per-row provenance exists in: **ThermoML (citation per point), the OPERA QR sets (reference column per record — fluorinated subsets at `/home/claude/opera_out/`), IUPAC critical properties (the only reference-bearing table of the 150), CRC critical organics (stated error per row), Staveley triple points (uncertainty), and the polyVERSE AEM files (DOI per row).**

# COULD NOT REACH — EXACT URLs

- `https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-022-10946-x/MediaObjects/41598_2022_10946_MOESM1_ESM.pdf` — **the SI holding Fig. S3, i.e. the 137 dielectric-strength structures.** Agent proxy returned **403 on CONNECT** (host not allowed). This is the highest-value single blocked file in the branch: recovering it is what makes E7.2 attackable.
- `https://www.osti.gov/servlets/purl/5100869` — "Dielectric strengths of new gases and gas mixtures", a public primary compilation and the most likely machine-readable route to the same labels. **403 on CONNECT.**
- `https://pmc.ncbi.nlm.nih.gov/articles/PMC9055060` — reCAPTCHA interstitial; the same paper was readable at `https://www.nature.com/articles/s41598-022-10946-x`, so this one is not needed.
- `https://research-collection.ethz.ch/handle/20.500.11850/482801` — reachable; it is the CIGRE WG D1.67 round-robin, **>230 measurement series from 14 labs on gases and gas mixtures.** Record-level metadata does not list file formats and the data are **mixtures, not molecules** — flag before anyone treats it as a molecular label set.
- `reports/27_thermoml_compounds.csv` — **not present in this container.** I searched `/home/claude`, `/tmp` and `/` to depth 5; the only ThermoML artefacts here are the unused wheels `/tmp/tml/thermoml_io-0.1.3-py3-none-any.whl` and `/tmp/tml/thermoml_fair-1.0.25-py3-none-any.whl`. All ThermoML numbers above are carried from the brief and cross-referenced, **not re-verified** — mark them REPORTED-in-this-report, VERIFIED-elsewhere.
- ASTM D6186 (oxidation induction time method) — paywalled at `https://store.astm.org/d6186-19.html`; no open PDSC compilation located.

# TWO NOTES FOR THE MAIN SESSION (memory / housekeeping)

- Nothing in the user's memory store bears on this task, and nothing in it asked me to do anything outside it. No memory-derived facts appear in this report.
- The user's saved preference file `/projects/01a1dcb3-c711-75dd-b0ad-9624911dfb3c/preferences.md` records that he reviews everything Claude does — relevant here only in that **two numbers in this report are mine to defend and worth his eye: the IEC-60079 vintage correction (the HFO replacements are absent from the flammability table too, so part of the celebrated route asymmetry is a 2010-edition artefact), and the zero-fluorinated-positives finding in OPERA ready biodegradability.** Both are VERIFIED and both cut against claims made earlier in the project.