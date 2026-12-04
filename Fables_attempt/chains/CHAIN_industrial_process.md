# Function-chain re-derivation — Industrial and process branch (10 categories)

Counts marked VERIFIED computed with RDKit 2026.09.2, substructure not regex.
PFAS-like = `[CX4](F)(F)[CX4](F)(F)` OR (`[CX4](F)(F)F` AND nF>=4); other nF>0 = lightly fluorinated.

---

## 1. MINING (17) — previously DEAD. **OVERTURNED**

**Q1.** Fluorosurfactant as (a) acid-mist suppressant in copper SX-EW electrowinning, dosed into
H2SO4/CuSO4 electrolyte at 45-50 degC under O2 evolution; (b) wetting agent in sulfuric heap/agitated
leach and alkaline cyanide leach; (c) foam stabiliser adjunct in flotation.

**Q2.** Two properties, and the second was never searched. It lowers surface tension so evolved O2
bubbles burst without throwing droplets and a persistent foam blanket forms -- **and it is not
consumed by the cell.** The electrolyte is hot sulfuric acid with anodic O2 evolution, Mn(VII)/MnO2
in many circuits, free cyanide in the leach branch. Oxidative and strong-acid survival is a
necessary condition, not a bonus.

**Q3.** Springer, *12th International Copper Conference* 2025, DOI 10.1007/978-3-032-00102-3_35
(Amoafo, Hight, Garcia, Makhotla, Ahmed, Ruiz): two **proprietary non-fluorine** surfactant
additives, explicitly framed as a replacement for the fluorine-based additive.

**Q4.** Judged on acid-mist suppression rate, copper recovery % and cathode quality against industry
benchmarks. No compound identity, no structures, no surface tension values, no stability data -- a
performance paper, not a dataset. The failure mode it is written against: a hydrocarbon surfactant
reaches the mist-suppression target in a fresh bath and is consumed in hot H2SO4 under anodic O2.
**The incumbent fluorosurfactant was never specified on oxidative stability because it does not
oxidise; every alternative must be.**

| # | Endpoint | Route | Role | Type |
|---|---|---|---|---|
| M1 | Rate constant for oxidation of the surfactant by the bath oxidant in aqueous acid, k (M^-1 s^-1), 45-60 degC | BOTH | **decision-maker** | molecular |
| M2 | Equilibrium surface tension of dosed electrolyte, gamma (mN/m, 25-50 degC) | BOTH | nice-to-have | molecular |
| M3 | Limiting area per molecule A_min (A^2/molecule) and surface excess Gamma_max (mol/cm^2) -- sets whether a coherent mist-suppressing film forms at dose | BOTH | nice-to-have | molecular |
| M4 | Mist suppression rate (% droplet mass reduction) | route-neutral in units but **formulation-level** | -- | descriptor-limited: cell hydrodynamics + bubble-size distribution |

M1 has **no dataset**. M2/M3 counts VERIFIED from `dl_surfpro/surfpro_literature.csv`: 1,503 rows,
**51 fluorinated (50 PFAS-like, 1 lightly), min nF = 4**; among the 51 -- gamma at CMC 18,
Gamma_max 18, A_min 18, Pi_CMC 6, pC20 6, CMC 50.

**Rule 4:** those 18 gamma values come from **3 distinct references**; the 50 CMC values from 9.
T span **20-27 degC only**. 1,158 of 1,503 rows are multi-component ionic (30 of the 51
fluorinated) -- do not drop mixtures.

**Rule 1 trap in the same folder:** `dl_surfpro/surfpro_imputed.csv` (1,476 rows) carries `_std`
columns -- those values are **model-imputed, not measured.** Never union with the literature file.

ThermoML match: *surface tension liquid-gas*, 216 fluorinated.

Confidence: VERIFIED on SurfPro counts, REPORTED on M1's existence, UNCERTAIN on M1 data volume.

---

## 2. PHOTOGRAPHIC INDUSTRY (108) — **partially overturned**

- **Q1.** Fluorosurfactant coating aid in aqueous gelatin layers of silver-halide film/paper, plus
  fluorinated antistat layers; applied in multi-layer slide/curtain coating at high web speed.
- **Q2.** Not equilibrium gamma. The layer is created in 1-100 ms, so what matters is gamma **at that
  age** -- dynamic surface tension -- *and* the molecule must not diffuse into or destabilise the
  adjacent gelatin/emulsion layers or fog the silver halide. Two properties: ms-timescale surface
  activity and chemical inertness toward the emulsion.
- **Q3.** Hydrocarbon/siloxane coating aids (Triton X-200, Olin 10G class), saponin historically.
- **Q4.** They reach the same equilibrium gamma and are too slow at the coater timescale, giving
  repellency spots and uneven coating; some are emulsion-active. US6747169 (Fuji Photo Film, filed
  2002-08-02, priority 2001-08-02, granted 2004-06-08) states the criterion as high-speed coating
  "without defects such as repelling and uneven coating" plus avoidance of static marks --
  **qualitative, no tabulated gamma in the first 100k characters, no millisecond timescale named.**

| Endpoint | Route | Role | Type | Counts |
|---|---|---|---|---|
| P1: dynamic surface tension gamma(t) at surface age 1-100 ms, mN/m | BOTH | **decision-maker** | molecular | DST-SurfDB (Zenodo 10.5281/zenodo.21118257, CC BY 4.0): 979 series, 233 surfactants, >=30 fluorinated incl. PFPE carboxylates/amides/betaines, **method + source DOI per record** -- REPORTED, not opened |
| P2: equilibrium gamma | BOTH | nice-to-have | molecular | as section 1 |
| P3: photographic fog / emulsion inertness | PFAS-ROUTE | nice-to-have | **descriptor-limited: silver-halide grain surface + adsorption on a solid colloid** | none |

No existing model. **Operational finding:** the 108 substance records are fluorosurfactants that
recur in printing and cleaning -- de-duplicate by InChIKey against those live categories rather than
build for a collapsed application.

**Verdict: the category is dead as a build target; the endpoint P1 is alive and belongs to
printing/coating.**

---

## 3. ANTIFOAMING AGENT (11) — **OVERTURNED, and it splits cleanly**

- **Q1.** Fluorinated (PFPE, fluoroacrylate) antifoam in non-aqueous and hot/aggressive media --
  lubricants and turbine oils, inks and coatings where silicone is forbidden (craters, catalyst
  poisoning), acid and solvent process streams.
- **Q2.** Calhoun, Chandran Suja & Fuller, arXiv:2108.10440 (2021): an effective antifoam liquid has
  **lower surface tension than the foaming liquid and is insoluble in it.** Quantitatively,
  entry E = sigma_GL + sigma_AL - sigma_AG; bridging B = sigma_GL^2 + sigma_AL^2 - sigma_AG^2;
  spreading S = sigma_GL - sigma_AL - sigma_AG. A low entry barrier is required for any antifoaming
  action, and for dynamic foams the **dynamic**, not equilibrium, tensions are the right ones.
  Non-aqueous foaming liquids sit at ~15-30 mN/m against water's ~72 -- that is why organic-phase
  antifoaming is hard and why fluorine, which lowers sigma_AG further than hydrocarbon can, is the
  incumbent.
- **Q3.** Polysiloxane and fluorosilicone antifoams (Momentive FF190 class), polyether/EO-PO block
  antifoams, hydrophobed silica dispersions, mineral-oil antifoams.
- **Q4.** In water, almost anything can undercut 72 mN/m, so hydrocarbon/silicone works. In a
  15-30 mN/m organic liquid the alternative often **cannot get sigma_AG below sigma_GL at all**, so
  E <= 0 and the globule never enters the interface. Silicone can, but is excluded on secondary
  grounds (air release in turbine oil, crater defects in coatings).

| Endpoint | Route | Role | Type | Counts / provenance |
|---|---|---|---|---|
| A1: sigma_AG -- surface tension of the **neat** candidate antifoam liquid, mN/m at stated T | BOTH | **decision-maker (necessary condition / exclusion screen)** | molecular, pure-liquid | the five `chemicals` pure-liquid compilations union to **55 fluorinated, 30 at nF <= 3** -- the only asset in the project reaching the low-fluorine end, and exactly the right object here (REPORTED). ThermoML match: *surface tension liquid-gas*, 216 fluorinated |
| A2: E, B, S | BOTH | decision-maker in principle | **capped** -- needs sigma_AL, a liquid-liquid interfacial tension, the same object as gamma_ow which the project settled negative at structure level | -- |
| A3: gamma_AG(t) at foam-film lifetime | BOTH | nice-to-have | molecular | DST-SurfDB, as P1 |

**This is the clearest win in the branch:** antifoam was declared dead on the strength of "no
gamma_ow", but gamma_ow is only one of the three tensions, and the one that does the excluding --
sigma_AG -- is a pure-liquid property with the project's best low-fluorine asset behind it.

**Verdict OVERTURNED for A1/A3, confirmed capped for A2.** No existing model. Q2 chain VERIFIED
against the preprint; counts REPORTED.

---

## 4. DISPERSIONS (8) — **OVERTURNED, and the endpoint is not a surface property at all**

- **Q1.** Fluorosurfactant as the dispersing agent in aqueous dispersion (emulsion) polymerisation of
  TFE/VDF -- APFO/PFOA historically, now ADONA, HFPO-DA and PFPE acids.
- **Q2.** Micellar dispersion of the monomer is the *half* the sweep saw. The real reason is that the
  surfactant sits in the reaction medium with a growing perfluoroalkyl radical and must not react
  with it. US9074025 defines **telogenic behaviour** as behaviour that inhibits the polymerisation,
  locates it in the surfactant's **C-H bonds**, and states that fluorosurfactants can have
  "minimal-to-no telogenic activity". A surfactant with abstractable hydrogen caps the chain and PTFE
  never reaches high molecular weight.
- **Q3.** Hydrocarbon surfactants, neat or passivated: SDS (especially preferred), Versatic 10
  (Resolution), Avanel S (BASF), Lankropol K8300 (Akzo Nobel), Emulsogen SB10 (Clariant), Polirol
  TR/LNA (Cesapinia); nucleants Triton X, Tergitol 15-S/TMN (Dow), Pluronic R, Iconol TDA (BASF).
  Also US12460020 (fluorinated + non-fluorinated surfactant combinations).
- **Q4.** They fail by chain transfer, and the patent's whole invention is a workaround rather than a
  selection: oxidative **passivation** of the hydrocarbon surfactant with H2O2/persulfate +/- Fe or
  Cu at 1-50 degC (reactivity falls off sharply above 45 degC). Acceptance criteria are process
  quantities -- space-time yield (g/L*hr), batch time, coagulum <= 5 wt% -- with passivation counted
  meaningful at >= 10 % STY gain; Example 1 Table 1 reports > 300 % STY increase passivated vs
  unpassivated.

| Endpoint | Route | Role | Type |
|---|---|---|---|
| D1: chain-transfer constant of the surfactant to the propagating fluoroalkyl radical, C_s = k_tr/k_p (dimensionless, per monomer unit, at bath T) | **PFAS-FREE-ROUTE decision-maker** (the incumbent is specified as "no measurable transfer"; only the alternative is ever tested) | **decision-maker** | molecular, repeat-unit-referenced |
| D2: CMC and gamma at polymerisation T | BOTH | nice-to-have | molecular -- SurfPro as section 1 |
| D3: STY / coagulum wt% | -- | not an endpoint | reactor-level |

**Data status:** no curated C_s dataset located with fluoroalkyl radicals. The classical Mayo
chain-transfer constant tables (Polymer Handbook; styrene/MMA/VAc propagating radicals) are the large
mostly-non-fluorinated base; nothing fluorinated. Automated-flow FRP kinetics work exists
(RSC *React. Chem. Eng.* 10.1039/d5re00264h, 2026) but is not a C_s compilation.

**Verdict: OVERTURNED as an endpoint, confirmed data-poor.** No existing model.

---

## 5. ELECTROLESS PLATING (named in Gluge, no SI sheet) — previously unworked, now live

- **Q1.** Fluorosurfactant wetting agent / pit preventer in acid Ni-P hypophosphite baths at
  85-95 degC; separately, PTFE particles co-deposited to make Ni-P-PTFE composite coatings.
- **Q2.** Lowers gamma so evolved H2 releases from the part instead of pinning and pitting -- **and
  survives 85-95 degC at pH 4.5-5.5 in a reducing hypophosphite bath for many metal turnovers**
  (bath life is the economics of EN).
- **Q3.** Hydrocarbon and siloxane wetting agents; mechanical air agitation; for the composite branch,
  hBN, graphite, MoS2, WS2.
- **Q4.** Wetting agents hit the gamma target and hydrolyse/decompose over bath life, shortening it;
  the particle branch fails or succeeds on something else entirely -- particle dispersion and
  co-deposition rate.

| Endpoint | Route | Role | Type | Counts |
|---|---|---|---|---|
| EL1: hydrolytic/thermal survival of the additive in the bath -- fraction intact after t at 90 degC, pH 5 (%), or hydrolysis rate constant (s^-1) | BOTH | **decision-maker** | molecular | no dataset |
| EL2: gamma of the dosed bath (mN/m, 90 degC) | BOTH | nice-to-have | molecular | SurfPro is 20-27 degC only (VERIFIED) -- **temperature gap, not a data gap**; ThermoML surface tension is temperature-resolved, join it |
| EL3: Ni-P-PTFE coefficient of friction / PTFE vol% in deposit | BOTH | decision-maker for the composite sub-use | **descriptor-limited: particle surface charge/zeta potential, particle size distribution, dispersion stability** -- not a molecular or repeat-unit property at all | -- |

---

## 6. ELECTROPLATING (46) — and the shared-endpoint question answered

- **Q1.** Fluorosurfactant fume/mist suppressant in hexavalent chromium plating and anodising tanks;
  pit preventers in nickel.
- **Q2.** Drops bath gamma to the regulated value **and is not oxidised by Cr(VI) at 50-60 degC.**
- **Q3.** Hydrocarbon/short-chain fluoro suppressants on CARB and SCAQMD approved-product lists;
  mechanical suppression (polypropylene balls, foam blankets, tank covers); conversion to trivalent
  chromium.
- **Q4.** A hydrocarbon suppressant reaches the gamma limit, passes the compliance test, and is then
  consumed in the bath -- **it fails in service while passing the regulation.**

| Endpoint | Route | Role | Type |
|---|---|---|---|
| E1: oxidation rate constant by Cr(VI) in aqueous acid at 50-60 degC | BOTH | **decision-maker** | molecular, no dataset |
| E2: bath gamma, scored against **33 dyn/cm** (40 CFR 63.342 tensiometer limit; 40 dyn/cm stalagmometer) | BOTH, genuinely route-neutral -- one number judges both routes | nice-to-have for service, **mandatory for compliance** | molecular |

The 7 dyn/cm stalagmometer-tensiometer gap stays **our** dynamic-surface-tension hypothesis; Method
306B gives no rationale and its calibration section reads "[Reserved]". Score against 33 since
ASTM D1331-89 is near-equilibrium.

**Rule 6 flag, confirmed:** the CARB and SCAQMD fume-suppressant lists are **trade-name tables with
no machine-readable structures** -- not datasets. Do not count them.

### The shared-endpoint claim: CONFIRMED

Mining's M1 and electroplating's E1 are the same object under a different oxidant -- rate of
oxidation of a candidate surfactant molecule in hot aqueous acid by a strong oxidant (Cr(VI) at
50-60 degC in plating; anodic O2 plus Mn(VII) at 45-50 degC in electrowinning). **Both have the
identical acceptance asymmetry: the fluorosurfactant was never characterised because it does not
oxidise, so every data point that could exist belongs to the alternative.**

One category was called the sweep's best model fit and the other was called "no molecular dataset of
any kind" -- on the same endpoint, with the same absent data. **That is a method artefact, not a data
finding, and it is the strongest single piece of evidence that the first sweep's deaths came from
guessing the endpoint before asking Q2.**

Soldering (section 8) and electroless plating (section 5) add a third and fourth member to the same
family under different attackers (260 degC air; 90 degC hypophosphite), so **the family is worth
building once for four categories.**

---

## 7. MANUFACTURE OF METAL PRODUCTS (65) — previously unworked, now live

- **Q1.** Fluorinated solvents in vapour degreasing of machined parts; PTFE and fluorinated additives
  in metalworking fluids, drawing compounds and dry-film lubricants; fluorosurfactants in cleaners
  and conversion-coating baths.
- **Q2.** For the degreasing sub-use -- where the sweep stopped at one property -- the solvent must
  dissolve oils **and be non-flammable in a hot open vapour zone, boil in a narrow usable window, and
  be azeotropically recoverable.** Fluorination buys non-flammability, not solvency.
- **Q3.** HFO-1336mzz(Z) (Opteon SF79), trans-1,2-dichloroethylene blends, HFE-7100/7200 (3M Novec),
  modified alcohols, hydrocarbon and aqueous cleaning.
- **Q4.** Hydrocarbon and alcohol replacements match or beat the solvency target and then **have a
  flash point**, which rules them out of an open-top degreaser; the fluorinated replacements keep the
  non-flammability and are then judged on atmospheric lifetime and GWP.

| Endpoint | Route | Role | Type | Counts (all VERIFIED) |
|---|---|---|---|---|
| MP1: normal boiling point, degC | BOTH | nice-to-have | molecular | `BP_2.9_update.csv` 2,426 rows / 2,381 compounds / **336 fluorinated (221 PFAS-like, 115 lightly)**; 113 distinct `pub_source_name` |
| MP2: vapour pressure, log10 mmHg | BOTH | nice-to-have | molecular | `VP_2.9_update.csv` 3,945 / 3,821 / **339 F (135 / 204)**, 77 sources |
| MP3: **OH radical rate constant k_OH** (cm^3 molecule^-1 s^-1) -- the atmospheric-lifetime half of the GWP gate | **PFAS-FREE-ROUTE decision-maker** | **decision-maker** | molecular | `AOH_QR.sdf`: 692 molecules, **96 fluorinated (40 PFAS-like, 56 lightly)**; per-row `OH Reference`, 124 distinct overall, **42 among the fluorinated**; T 21-27 degC (608 at 25.0 degC) |
| MP4: flash point / lower flammability limit | BOTH | **decision-maker** (hard gate for the alternative) | molecular | no asset in this tree |
| MP5: Kauri-butanol value or Hansen parameters | BOTH | nice-to-have | molecular, mixture-referenced | `dl_hsp/` holds hspipy (a predictor, not data) |
| MP6: boundary-lubrication coefficient of friction of a PTFE dry film | BOTH | decision-maker for the lubricant sub-use | **descriptor-limited: crystallinity, transfer-film morphology, filler dispersion** | -- |

**Existing model with a split -- the only Rule-7-compliant one in the branch:** `AOH_QR.sdf` ships
OPERA's own **predefined split flag `Tr_1_Tst_0` = 516 train / 176 test compounds**, target log k_OH,
measured values with a per-row literature citation, descriptors = OPERA/PaDEL 2-D with kNN consensus,
code and weights public (OPERA, NIH/NCCT, open). Split type is OPERA's curated random/rational split,
**not scaffold or temporal** -- note that when quoting it.

**Rule 1 flag on all six OPERA update CSVs:** `value_point_estimate` is a **curated consensus
aggregated across sources** -- the provenance column reads e.g. `"OChem(1), LookChem(1)"`, i.e.
source names with report counts, so provenance is per row but the *value* is not a single
measurement. Measured-derived, not measured. The `*_checked_*.xlsx` siblings are separate hand-checked
versions and must not be unioned with the CSVs without de-duplication.

---

## 8. SOLDERING (22) — previously unworked, now live

- **Q1.** Fluorosurfactant wetting agent in water-based and no-clean fluxes; fluorochemical
  **anti-creep** coatings that stop flux wicking along leads (US6758389); PTFE on wave-solder pallets
  and in solder masks.
- **Q2.** Lowers flux gamma so it spreads and displaces oxide over the whole pad -- **and survives
  240-260 degC reflow/wave without charring**, because a decomposed surfactant is an ionic residue
  under a conformal coating.
- **Q3.** Glycol-ether/alcohol carriers with rosin or organic-acid activators and hydrocarbon
  surfactants; VOC-free water-based fluxes.
- **Q4.** They reach the gamma and spread target cold and char at peak reflow, leaving residue that
  fails SIR and delaminates the conformal coating. Grounding data from INVENTEC (Guene, Anisko,
  Puechagut, electronics.org -- no PFAS content, a false lead on substance but a real one on
  criteria): solvent gamma sets spread directly (isopropanol 22 mN/m -> 5 cm spread; water 73 mN/m ->
  2 cm), and **residue surface energy sets coating adhesion** (>= 44 dyn/cm bare board -> 0 %
  delamination; 38 -> 5 %; 32 -> 30 %).

| Endpoint | Route | Role | Type |
|---|---|---|---|
| S1: thermal decomposition onset T_d, degC (TGA, stated ramp/atmosphere) | BOTH | **decision-maker** | molecular -- no curated organofluorine T_d set located |
| S2: gamma of the flux vehicle, mN/m at 25 degC | BOTH | nice-to-have | molecular -- ThermoML surface tension liquid-gas (216 F) is the right object |
| S3: critical surface tension of the cured anti-creep film, mN/m | PFAS-ROUTE | decision-maker for that sub-use | **descriptor-limited: solid surface energy / cured-film composition** |
| S4: wetting-balance force (mN), spread diameter (cm), SIR (GOhm) | -- | not endpoints | assembly-level |

---

## 9. OIL AND GAS (101 — the heaviest sheet in the branch)

- **Q1.** Four distinct sub-uses: fluorosurfactant wettability modifiers / non-emulsifiers / flowback
  aids in stimulation and gas-condensate near-wellbore treatment (Capstone FS-series class, Chemours,
  via ChemPoint; formerly Zonyl); AFFF at tank farms and refineries; fluoroelastomer and PTFE seals,
  packers, valve seats and linings downhole; fluorinated corrosion inhibitors.
- **Q2.** For the condensate sub-use the point is **not** low gamma -- it is making the rock
  preferentially **gas-wetting**, i.e. driving the liquid contact angle past 90 deg, **while surviving
  120-150 degC and formation brine for months.** Nowrouzi, Mohammadi & Khaksar Manshad,
  *Petroleum Science* 17:1655-1668 (2020), DOI 10.1007/s12182-020-00446-w, on synthesised sodium
  p-perfluorononenyloxy benzene sulfonate: CMC 3,500 ppm, gamma at CMC **21.363 mN/m** (pendant drop,
  298 K), contact angle rising **87.94 deg -> 106.03 deg** over 30-240 min at 373 K and reaching
  **124.72 deg** at 313 K / 6,500 ppm; spontaneous imbibition cut from ~91 % PV to ~2 %; TGA ~28 %
  mass loss by 300 degC.
- **Q3.** Nonionic ethoxylates, zwitterionics, siloxanes, silica nanoparticles; fluorine-free foam
  concentrates for the AFFF branch; HNBR/PEEK/PTFE-free elastomers for seals.
- **Q4.** Hydrocarbon surfactants reach the gamma figure and **cannot push the liquid contact angle
  past 90 deg** -- they make the surface less water-wet, not gas-wet -- and they cloud out or degrade
  at reservoir temperature and salinity. Fluorine-free foams are separately route-blocked by
  MIL-PRF-24385's spreading-coefficient > 3 against cyclohexane (confirmed route-biased; do not
  propose).

| Endpoint | Route | Role | Type | Counts |
|---|---|---|---|---|
| OG1: liquid contact angle on treated carbonate/sandstone, deg, at stated T and ppm | BOTH | **decision-maker** | **descriptor-limited: treated-solid surface energy, mineral surface, adsorbed-layer orientation** | -- |
| OG2: cloud point / Krafft point in brine, degC at stated TDS | BOTH | **decision-maker** (the alternative's hard gate) | molecular | no dataset located |
| OG3: thermal decomposition onset, degC (TGA) | BOTH | nice-to-have | molecular | same gap as S1 |
| OG4: gamma and gamma_lv of the treatment fluid | BOTH | nice-to-have | molecular | SurfPro / ThermoML surface tension liquid-gas |
| OG5: elastomer volume swell % and rapid-gas-decompression resistance in scCO2/H2S | BOTH | decision-maker for the seal sub-use | **descriptor-limited: polymer crystallinity, crosslink density, filler** | -- |
| OG6: Henry's law constant | BOTH | nice-to-have | molecular | `HL_2.9_update.csv` **VERIFIED** 1,536 rows / 1,516 compounds / **145 F (43 PFAS-like, 102 lightly)**, atm*m^3/mol log10, 46 sources |
| OG7: logP | BOTH | nice-to-have | molecular | `LogP_2.9_update.csv` **VERIFIED** 4,191 / 4,062 / **298 F (71 / 227)**, 70 sources |

**Rule 4, the branch's best exemplar after the 390-point interfacial-tension trap:** the Nowrouzi
paper is **84 contact-angle records / 1 compound / 0 independent replications** -- 84 numbers from one
molecule crossed with 7 concentrations x 3 temperatures x 4 times. The gas-wetting literature is
record-dense and compound-empty, exactly the shape that makes a category look data-rich from an
abstract and collapse on inspection.

---

## 10. SOIL REMEDIATION (7) — the category inverts

- **Q1.** PFAS is the contaminant, not the functional additive. "Use" here means sorbents, amendments
  and destruction trains applied to PFAS-impacted soil.
- **Q2.** The property that makes PFAS the problem is the one to predict: partitioning onto soil
  organic carbon and minerals, and the C-F bond's resistance to the oxidants and reductants in every
  destruction train.
- **Q3.** Activated carbon, ion-exchange resin, RemBind/MatCARE-type amendments; destruction by
  UV/sulfite advanced reduction, electrochemical oxidation, hydrothermal alkaline treatment, thermal
  desorption.
- **Q4.** Sorption only immobilises, so the decision moves to destruction, and there the
  alternative-vs-incumbent framing collapses: everything is judged on **extent of defluorination** --
  the one category whose decision-maker is a destruction endpoint rather than a performance endpoint.

| Endpoint | Route | Role | Counts / provenance | Existing model |
|---|---|---|---|---|
| SR1: log K_d / K_oc on soil, L/kg | BOTH | nice-to-have (immobilisation only) | 2025 ES&T sorption set, CC BY 4.0: **47 PFAS**, 451 soils, 47 studies, 1,227 entries after outlier removal, **per-row derivation flags -- 7 % from K_oc, 14 % from isotherm fits** | reports NRMSE 0.07, RPD 3.16; **no R^2, no RMSE, no test size, no released code, and it takes XLogP3 (a predicted descriptor) as an input.** Unusable by Rule 7. SHAP ranks MW first; the 2026 companion puts its molecular descriptor at 68-95 % of main effects, and is the project's clearest split artefact: validation R^2 77.9 -> 84.9 % as predictors are added while **external R^2 collapses 52.4 -> 19.2 %**, lead descriptor correlating with MW at R^2 = 1.00 |
| SR2: % defluorination (F- released / total F) at fixed dose | BOTH | **decision-maker** | no open curated set reached | two 2026 papers exist, neither openable |
| SR3: reduction potential of the C-F/C-I centre, V vs ref | BOTH | **decision-maker** for reductive trains | **45 perfluoroalkyl halide reduction potentials**, CC BY 4.0, 0.1 M Bu4NPF6 in acetonitrile on Ag, Pt, glassy carbon -- **the entire deposit is one PDF**, no CSV, no SMILES; hand transcription required | -- |
| SR4: C-F bond dissociation energy, kcal/mol | BOTH | nice-to-have | **NEW ASSET: UNSW deposit DOI 10.26190/UNSWORKS/31135, CC BY 4.0** (supplementary to Junming Ho, 2025) -- optimised XYZ geometries plus **CSVs containing numerical descriptors, string representations of PFAS, and C-F bond dissociation energies**, grouped by thesis chapter; `ch5_energies.tgz` reprints data from *J. Phys. Chem. A* 2023, 127, 7943-7953. Compound count not stated; level of theory not stated. **Model-computed, not measured.** UNCERTAIN until opened | -- |

---

## 11. Dead or against-building verdicts OVERTURNED

1. **Mining** -- fluorosurfactant suppresses acid mist *and is not consumed by a hot
   H2SO4/O2/Mn(VII) bath*; hydrocarbon replacements hit the gamma target then degrade, so the
   endpoint is an aqueous oxidation rate constant -- the same one electroplating was built on.
2. **Antifoaming agent** -- killed for lacking gamma_ow, but E/B/S need three tensions and the one
   that excludes candidates is sigma_AG, the neat antifoam's own surface tension, a pure-liquid
   property with the project's only nF <= 3 asset (30 of 55 fluorinated) behind it.
3. **Dispersions** -- the reason for a fluorosurfactant in TFE emulsion polymerisation is not
   micellisation but the absence of abstractable C-H; hydrocarbon surfactants chain-transfer and cap
   the polymer, so the endpoint is a chain-transfer constant C_s, not a surface property, and nobody
   searched for it.
4. **Electroless plating** (unworked -> live) -- pit prevention requires gamma *and* survival of
   90 degC pH-5 hypophosphite over bath life; the wetting agent's gamma is met by alternatives and
   the bath life is not.
5. **Photographic, partially** -- equilibrium gamma is the wrong object; DST at the 1-100 ms coater
   timescale is the endpoint, DST-SurfDB serves it with method and DOI per record, and the right move
   is InChIKey de-duplication into printing and cleaning rather than a build for a collapsed
   application.
6. **Manufacture of metal products** (unworked -> live, with the branch's only Rule-7-compliant
   model) -- degreasing solvent choice is non-flammability plus solvency plus lifetime, not solvency
   alone; k_OH is the replacement's gate and `AOH_QR.sdf` holds 96 fluorinated with per-row citations
   and a 516/176 predefined split.
7. **Soldering** (unworked -> live) -- flux surfactants must spread cold *and* survive 240-260 degC;
   hydrocarbon surfactants char into residue that fails coating adhesion, so T_d is the endpoint.
8. **Oil and gas** (unworked -> live) -- condensate treatment is judged on driving the contact angle
   past 90 deg, which hydrocarbon surfactants cannot do at any gamma, plus brine/temperature
   survival; the sub-use looks data-rich only because 84 records come from one molecule.

---

## 12. Confirmed dead or capped, classified

- **Photographic as a category (not as an endpoint) -- PRINCIPLED.** Gluge's 87 patent-identified
  PFAS and 108 substance records resolve to patents with qualitative claims; US6747169 states its
  criterion as absence of repelling and uneven coating, with no tabulated values and no millisecond
  timescale. Analogue film coating is a collapsed industry, so no new measurements are coming. The
  endpoint survives in printing/coating; the category does not.
- **gamma_ow / sigma_AL at structure level -- DATA-ONLY**, now confirmed from a second direction.
  Antifoam's E, B and S all require sigma_AL. The two prior candidates were 3 surfactants with zero
  fluorinated and the 390-point/5-surfactant trap. Capped, and it caps **A2 only** -- not antifoam,
  not oil and gas.
- **M4 mist-suppression rate, S4 wetting balance/SIR, D3 space-time yield and coagulum --
  PRINCIPLED.** Cell-, assembly- and reactor-level acceptance tests, not molecular quantities,
  however clean their units. D3 carries the extra defect that its threshold (>= 10 % STY gain) is
  defined relative to the *same* surfactant unpassivated, so it cannot rank candidates at all.
- **CARB and SCAQMD fume-suppressant product lists -- Rule 6, not datasets.** Trade-name tables, no
  machine-readable structures.
- **`dl_surfpro/surfpro_imputed.csv` -- provenance-dead.** 1,476 rows with paired `_std` columns:
  imputed model output. Never union with `surfpro_literature.csv`.
- **DESCRIPTOR-LIMITED, real but unbuildable on current features** (platform findings, not dead
  endpoints): EL3 Ni-P-PTFE co-deposition (particle zeta potential, size distribution, dispersion
  stability) / MP6 PTFE dry-film friction (crystallinity, transfer-film morphology) / S3 anti-creep
  film critical surface tension (cured solid surface energy) / OG1 treated-rock contact angle
  (mineral surface energy, adsorbed-layer orientation) / OG5 elastomer swell and
  rapid-gas-decompression (crosslink density, filler, phase) / P3 photographic fog (silver-halide
  grain surface).
- **TEMPERATURE-LIMITED rather than absent:** SurfPro's entire fluorinated subset is 20-27 degC
  (VERIFIED), while electroless plating needs 90 degC and electrowinning 45-50 degC. A conditions
  gap, and ThermoML's temperature-resolved surface tension is the join that closes it.

---

## 13. Could not reach — exact direct URLs

- `https://www.sciencedirect.com/science/article/abs/pii/S0011916426009446` -- "A machine
  learning-based framework toward predicting PFAS degradation and defluorination in electrochemical
  oxidation with automated EE/O estimation". Site client_error through the proxy. **Most relevant
  unseen artefact for SR2.**
- `https://pubmed.ncbi.nlm.nih.gov/41553399/` -- "Using Machine Learning to Predict First-Order
  Reaction Rate Constants of PFAS Degradation". reCAPTCHA. Second-most relevant for SR2.
- `https://api.crossref.org/works?...` -- proxy 403, so neither of the two above could be resolved by
  DOI metadata either.
- `https://kinetics.nist.gov/solution/` -- NDRL/NIST Solution Kinetics Database SRD 40, DOI
  `10.18434/T41S3Q`, NIST open licence, last updated 2002-01-01. **Proxy 403 (CONNECT tunnel
  failed).** **The single most important unreached asset in the branch:** the aqueous-phase
  rate-constant compilation that M1 and E1 need, searchable by reactant. Data.gov lists no bulk
  download, so counts are UNCERTAIN.
- Notre Dame Radiation Laboratory JPCRD compilations -- PDFs only:
  hydrated electron / H atom / OH-O- in aqueous solution, 1988, 66 MB --
  `https://notredame.box.com/shared/static/a2vav97qec5thy5bwo72.pdf` /
  one-electron reduction potentials of free radicals in aqueous solution, 1989, 17.9 MB --
  `https://notredame.box.com/shared/static/p08hhwscvx8bqh4a2u1c.pdf` /
  peroxyl radicals in fluid solution, 1990, 16.1 MB --
  `https://notredame.box.com/shared/static/mr2ify17zc6g8o357nnt.pdf`.
  Same shape as the 45-reduction-potential deposit: real values, no CSV, no SMILES, transcription
  required.
- `http://hdl.handle.net/1959.4/104872` -- landing page for UNSW DOI 10.26190/UNSWORKS/31135 (SR4).
  Handle resolver returned client_error; only `ch5_energies.tgz` is named on the researchdata.edu.au
  record, so per-file URLs are unknown and the compound count unverified.
- US9074025 and US6747169 full texts are 443k and 321k characters; the first 100k of each was read.
  The example tables that would quantify telogenicity per surfactant (D1) and give photographic gamma
  values (P1/P2) sit past that offset and were **not** read.
