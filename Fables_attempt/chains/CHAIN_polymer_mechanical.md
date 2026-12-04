# Re-derivation of endpoints for nine PFAS use categories

All counts marked VERIFIED were produced by opening the file and counting here, with RDKit substructure matching (no regex). Audit scripts: `/home/claude/aud_x/{nfutil,aem,aem2,aem3,gas,batch1,batch2,batch3,batch4,hsp,hspm,m2,m3,m4}.py`. Fluorine counting uses a repaired SMILES normaliser — my first pass bracketed `*` inside existing `[*]` tokens and reported 241/394 AEM SMILES unparseable; the true figure is 1/394. Anyone reusing a `str.replace('*','[*]')` normaliser in this project is producing false unparseable counts.

Nothing in the user's memory store bore on this task and I used none of it.

---

## 1. MACHINERY AND EQUIPMENT (10 substances) — dead verdict PARTLY OVERTURNED

**Q1.** Virgin and filled PTFE (glass-, carbon-, bronze-, graphite-filled) as dry-running journal/thrust bushings, piston rings in oil-free compressors, rotary lip-seal energisers, PTFE-lined spherical bearings (Saint-Gobain NORGLIDE, Trelleborg Turcon), and PTFE/PFPE greases in sealed-for-life bearings. Also PTFE-coated fasteners and the lining of chain/conveyor wear strips.

**Q2 — first answer:** "low friction". **Pushed past it:** PTFE lubricates because its helical, weakly-interacting lamellae slip along crystal planes under shear and transfer a 10–100 nm oriented film onto the steel counterface; thereafter sliding is PTFE-on-PTFE. The three things being bought are (a) that the transfer film forms and re-forms, (b) that static ≈ dynamic friction so there is no stick-slip at breakaway, and (c) **that the modulus is low enough to conform to a rough counterface while the material does not adhere to it** — i.e. low surface free energy at the sliding interface. (c) is molecular. (a) and (b) are not.

**Q3.** PEEK and carbon-fibre PEEK (Victrex, Ensinger TECAPEEK), UHMWPE, graphite/MoS₂-filled polyimide (DuPont Vespel SP-21), POM-based (Oiles 500 series), bronze-backed sintered bearings, DLC coatings, and solid-lubricant-dispersed epoxies.

**Q4 — a different property.** PEEK and Vespel do not form a PTFE-type transfer film; they survive by high compressive strength, hardness and glass transition well above service temperature, carrying load with an added solid lubricant. The consequence is measurable and asymmetric: they are specified on **creep/cold-flow and compressive yield**, where PTFE is simply conceded (designers add backup rings and accept cold flow), and they lose on breakaway friction (μ ≈ 0.2–0.4 dry vs 0.04–0.10 for PTFE). This extends the brief's creep-vs-friction asymmetry: **the incumbent and the alternative are never graded on the same number, and neither number is route-neutral by itself.**

**Endpoints generated**

| Endpoint | Route | Role | Type | Molecular? | ML buildable |
|---|---|---|---|---|---|
| Steady-state dynamic coefficient of friction against hardened steel, dimensionless, at stated PV | BOTH | decision-maker | tribological, system-level | **No — needs a crystallinity / lamellar-morphology descriptor the platform lacks** | No |
| Specific wear rate *k*, mm³/(N·m) | BOTH | decision-maker | tribological | **No — needs the same descriptor plus a filler-content field** | No |
| Polymer surface free energy γ_s, mJ/m² (repeat-unit quantity) | BOTH | nice-to-have | interfacial | Yes | Yes, on small-molecule transfer (SurfPro / ThermoML surface tension 216 F compounds), not on polymers |
| Compressive creep modulus at 23 °C / 10⁷ s, MPa | PFAS-FREE-ROUTE | decision-maker **for the alternative only** | mechanical | No — needs free-volume/entanglement descriptors | No |
| Thermal conductivity of the bearing polymer, W/m·K (frictional heat removal sets the PV limit) | BOTH | nice-to-have | thermophysical | Yes | **Thin: ThermoML has 44 fluorinated compounds, all small molecules; no fluoropolymer values** |

**Verdict — explicitly split, as instructed.** Friction and wear are **real endpoints and not repeat-unit properties**. The previous sweep's grounds (counterface, load, PV, filler) are correct as facts and wrong as a kill: the conclusion is *dead for our inputs, alive as an endpoint*, and the named missing descriptor is **degree of crystallinity plus lamellar/crystal-habit morphology of the semicrystalline fluoropolymer**, which a SMILES cannot express and which no deposit I opened carries. Confidence: VERIFIED for the data absence, REPORTED for the mechanism.

**A hard dead end, confirmed with its chain.** The one hardness deposit in the project, `polyVERSE/Other/AM_hardness/combined_dft_exp.csv`, is not merely structureless — **it is the wrong material class.** VERIFIED: 56,820 rows keyed only by `composition`, and the compositions are inorganic crystals and alloys (`Tl1Ag1Te2`, `Ag0.05Gd0.048Pd0.902`); **zero compositions contain fluorine**; 52,240 rows `only_dft`, 2,480 `only_exp`, 2,100 `overlapped`. Rule-4 inflation: categories 1–5 each hold exactly 10,798 rows — the same compositions scored by five different empirical hardness models — against only 2,830 experimental rows. Three numbers: 56,820 records / ~11,364 compositions / 5 model families + experiment, no references column. Dead, hard, and better resolution cannot revive it.

---

## 2. FLAME RETARDANTS (16) — dead verdict OVERTURNED, with a new source and a new endpoint

**Q1.** Two unrelated things sit in this category. (i) **Potassium perfluorobutane sulfonate (KPFBS, C₄F₉SO₃K)** at 0.05–0.8 % as the flame retardant of record in transparent polycarbonate — the only additive that reaches UL 94 V-0 in thin-wall PC without destroying transparency or molecular weight. (ii) **Fibrillating PTFE** at 0.1–0.5 % as the anti-drip agent in PC/ABS, PPE/HIPS and glass-filled PBT.

**Q2 — pushed past the first answer.** For KPFBS the first answer is "it is a flame retardant"; it is not, in the usual sense. It is a **char-promotion catalyst**: a fully dissociated, non-nucleophilic, non-hygroscopic anion that survives PC processing at 300 °C and catalyses Fries rearrangement and crosslinking of the carbonate backbone into char, without hydrolysing the chain during compounding. The properties bought are therefore **thermal decomposition onset of the salt, the conjugate-acid pKa (superacid-weak anion basicity), and hydrolytic inertness** — three molecular quantities, none of them a flammability number. For PTFE anti-drip, the property is the ability to fibrillate into a melt-spanning network under extrusion shear, raising melt strength so a burning drop does not detach.

**Q3.** KPFBS → **potassium diphenylsulfone-3-sulfonate (KSS)**, sodium 2,4,5-trichlorobenzenesulfonate, sodium perfluoro-free aryl sulfonates, phosphazenes (Fushimi Rabitle), cyclic phosphonates, silicone/siloxane FRs. PTFE anti-drip → high-MW silicone-acrylate core-shell rubbers (Mitsubishi Metablen S-2001), styrene-encapsulated PTFE masterbatches (still PFAS), ultra-high-MW PDMS.

**Q4 — a different property, and this is where the sweep went wrong.** KSS works by the same char mechanism but is **more hygroscopic and less thermally stable**, so it discolours PC and loses efficiency after moisture pickup; the sodium aryl sulfonates introduce a cation that attacks the carbonate linkage and drops molecular weight. So the discriminating endpoint between incumbent and alternative is **not LOI and not heat release** — it is the additive's thermal decomposition onset and water uptake. The anti-drip alternatives work by melt elasticity, which is again a morphology property, not a molecular one.

**New endpoint and a new digitisable source.** Walters & Lyon (DOT/FAA/AR-01/31) predicts only heat release capacity ηc, and ηc = h°c·(1−µ)/(T_decomp range) — its *numerator* is the net heat of complete combustion of the pyrolysis gases, h°c. That quantity has its own FAA source that the project has not touched:

**DOT/FAA/AR-TN97/8, "Heats of Combustion of High-Temperature Polymers" (Sept 1998).** REPORTED (read through WebFetch; `curl` to the host is proxy-blocked). 47 polymers. Columns verbatim: *Material (abbreviated name), [CAS Registry Number] · Trade Name, Manufacturer/Supplier · Repeat Unit Composition · Qc (kJ/g) · ΔShc (kJ/g) · ΔShc/ro (kJ/g-O₂)*. Qc is measured by oxygen bomb calorimetry; ΔShc is *computed* from Qc by the report's Eq. 7 (ΔShc = Qc − 21.96·w_H) — so the second column is **not an independent measurement**, a Rule-1 trap in the making. No ± on any row, so single determinations; **no per-row literature citation** (only CAS and supplier); provenance is dataset-level. Fluorinated entries: **PTFE (entry 2), hexafluorobisphenol-A cyanate ester (29), 6F-ETPP arylether (44) — three.**

Verified discriminator, and the reason this endpoint matters: **PTFE Qc = 6.68 kJ/g and ΔShc/ro = 10.44 kJ/g-O₂, against polyethylene 47.74 kJ/g and 13.01 kJ/g-O₂.** Per unit mass the fluoropolymer releases **7× less heat**; per gram of oxygen consumed the two are within 25 %. That is the whole fluorine flame-retardancy story in two numbers, and it says the decision-maker is the **mass-basis** net heat of combustion, not the oxygen-basis one. Nobody in this project has used either.

| Endpoint | Route | Role | Type | Molecular? | Data |
|---|---|---|---|---|---|
| **Net heat of complete combustion of the repeat unit, h°c, kJ/g** | BOTH | **decision-maker** | thermochemical | **Yes — repeat-unit, group-contribution-additive** | FAA TN97/8: 47 polymers, 3 fluorinated, 1 of them PTFE. Too small to train; it is the **anchor/transfer set** that the whole CHON heat-of-combustion literature can be fitted around. VERDICT: alive, REPORTED |
| Heat release capacity ηc, J/(g·K) | BOTH | decision-maker | fire-calorimetric | Yes (Walters & Lyon fit it from groups) | DOT/FAA/AR-01/117 Table 1 = **14 polymers measured, zero fluoropolymers** (REPORTED via WebFetch). So the MCC incumbent has no fluoropolymer anchor at all; TN97/8 supplies the missing one on the h°c axis. |
| Limiting oxygen index, vol % O₂ | BOTH | nice-to-have | fire test | Yes as a target, no mechanistic route | **Confirmed gap, not a dead endpoint**: Walters & Lyon contains no group-contribution LOI model; polyGNN reports LOI MAE 8.99 ± 1.01 % but its corpus is unreleased; polyVERSE has **no LOI file** (VERIFIED by exhaustive listing). No open SMILES-keyed LOI set exists. |
| Thermal decomposition onset T_d of the FR additive, °C | BOTH | **decision-maker for the salt/alternative pair** | thermal | Yes (small molecule) | No deposit found. polyGNN's T_d (RMSE 58.7 ± 3.3 K) is a *polymer* T_d and its corpus is unreleased. **Needs a new sweep of small-molecule TGA data.** |
| Melt elasticity / fibrillation propensity of the anti-drip agent | BOTH | decision-maker | rheological | **No — needs molecular weight, crystallinity and shear history** | None |

**MaCFP, checked and dead.** `github.com/MaCFP/matl-db` v1.0 (DOI 10.18434/mds2-2586), cloned here: the repository contains **PMMA and Wood only** — two material classes, zero fluorinated, >200 experiments on one PMMA. VERIFIED. It is worthless as a chemistry set but it is the right place to get the **inter-laboratory reproducibility floor** for MCC/cone-calorimeter heat release, the analogue of the 7.9 K Tg floor.

Blocked, with exact URLs: `https://fire.tc.faa.gov/pdf/01-31.pdf` and `https://fire.tc.faa.gov/pdf/01-117.pdf` — proxy `connect_rejected, HTTP 403`. Readable only through WebFetch, not downloadable. TN97/8 is at `https://rosap.ntl.bts.gov/view/dot/90175/dot_90175_DS1.pdf`, same situation.

---

## 3. AEROSPACE (21) — dead verdict OVERTURNED

**Q1.** Four distinct uses, and the sweep treated them as one. (i) FKM/FFKM O-rings, shaft seals and bladder fuel-cell seals (Chemours Kalrez, Solvay Tecnoflon PFR, Daikin DAI-EL). (ii) PFPE/PTFE greases and oils for oxygen systems, actuator screw jacks and high-vacuum bearings (Chemours Krytox, Solvay Fomblin). (iii) FEP/PTFE/ETFE primary wire insulation and wire markers under SAE AS22759. (iv) PTFE-lined control-rod bearings and Teflon-impregnated fabric liners in rod ends (AMS 3678 territory).

**Q2 — pushed past.** For the seals the first answer is "chemical resistance"; the actual purchased property is **near-zero volume swell in Jet A / Skydrol phosphate-ester hydraulic fluid across −40 to +200 °C**, which is a *solubility-parameter mismatch* between elastomer and fluid, not an inertness. For the oxygen-system greases the purchased property is **non-reactivity with pressurised gaseous and liquid oxygen** — and that is, again, **heat of combustion per unit mass and autoignition temperature in an oxygen atmosphere**, the same quantity as §2. The sweep never connected the two.

**Q3.** Seals → nitrile/HNBR, EPDM, silicone, and the newer polyphosphazene and perfluoropolyether-cured hybrids. Oxygen-service lubricants → **none; the alternative is to eliminate the lubricant** (dry film MoS₂, ceramic bearings, or a design change) — which is itself the honest answer and is worth recording. Wire → ETFE remains; the non-PFAS candidates are radiation-crosslinked polyalkene/polyimide-tape composites (already used in aerospace as "Kapton/Teflon" hybrid constructions, so the PFAS is not fully removed).

**Q4 — a different property.** Silicone and EPDM match or beat fluoroelastomer on **compression set** and low-temperature flexibility, and fail outright on fuel swell; the fluoroelastomer is the reverse. This is exactly the brief's compression-set-vs-fuel-swell asymmetry, now with its endpoint pair named. For oxygen service, hydrocarbon greases fail because their heat of combustion per gram is an order of magnitude higher — same endpoint as flame retardants, opposite industry.

**Endpoints**

| Endpoint | Route | Role | Type | Molecular? | Data (all VERIFIED unless noted) |
|---|---|---|---|---|---|
| **Hansen solubility parameters δD, δP, δH, MPa^0.5** (→ swell predicted from Ra distance to Jet A / Skydrol) | BOTH | **decision-maker** | thermodynamic | **Yes** | `/home/claude/dl/hsp/HSP_SMILES.csv`: **1,192 rows / 1,161 unique SMILES / 0 unparseable / 67 fluorine-containing, 12 of them with ≥2 consecutive CF₂**; three continuous targets in MPa^0.5. Plus `dl_hsp/x/hspipy/db.csv`: 249 rows / 247 unique / 1 unparseable / 11 F / 4 CF2×2, with molar volume, bp and ΔH_vap. **These are solvents, not polymers** — so the endpoint is buildable on the *fluid* side and the polymer side is missing. |
| Flory–Huggins χ, polymer–fluid, dimensionless | BOTH | decision-maker | thermodynamic | Yes | **Confirmed dead, with the chain.** `polyVERSE/Other/chi_parameter/chi_parameter.csv`: 1,586 rows = **58 polymers × 140 solvents**, 198 unique SMILES, 10 references, **zero fluorinated polymers** (the single F-containing SMILES is a solvent). Three numbers: 1,586 / 58+140 / 10. Better resolution cannot revive it; a fluorinated-polymer χ deposit would have to be created. |
| Cohesive energy density, cal/cm³ | BOTH | nice-to-have (a proxy for the above) | thermodynamic | Yes | `Cohesive_energy_density_2025_06_23.csv`: **294 polymers, 294 unique SMILES, 43 fluorinated (5 with ≥2 CF₂), 0 unparseable**, MD-computed, dataset-level provenance only, no references column. Usable. |
| Net heat of combustion, kJ/g, and ΔShc/ro, kJ/g-O₂ | BOTH | **decision-maker for oxygen service** | thermochemical | Yes | FAA TN97/8 as above. |
| Compression set at 70 h / 150 °C, % | PFAS-FREE-ROUTE | decision-maker for the alternative | mechanical | No — needs crosslink-density and filler descriptors | None |

Route-biased, confirmed and extended: **AMS 3678** as the brief has it; and I add that **AAMA/SAE-style resin-named specifications are route-biased by construction, not merely by threshold** — see §9.

---

## 4. PIPES, PUMPS, FITTINGS AND LINERS (9) — previously unworked; LIVE, and the best-supported branch in this report

**Q1.** PTFE-, PFA- and ETFE-lined carbon-steel pipe spools, lined butterfly and ball valves, PTFE-lined expansion joints and bellows, expanded-PTFE gasket tape and PTFE envelope gaskets, PTFE diaphragms in metering pumps, PFA-lined dip pipes and PTFE-packed valve stems — the whole chlor-alkali, HF, sulphuric and pharmaceutical-API transfer inventory.

**Q2 — pushed past.** First answer: "universal chemical resistance". Pushed: a liner fails in service by three distinct routes and only one of them is inertness. (a) **Permeation** of the process fluid or its vapour through the liner to the steel shell, where it condenses and corrodes the shell or blisters the liner off — this is a *transport* property, the permeability coefficient. (b) **Absorption-driven swelling and blistering on decompression** — the *solubility* coefficient. (c) **Cold flow of the liner at the flange face** — creep. The thing actually being bought is (a)+(b): the fluoropolymer's low solubility coefficient for polar species, not its reaction inertness.

**Q3.** PEEK- and PFA-free alternatives: PVDF-lined (still PFAS), PP- and PE-lined (Crane Resistoflex, Dow), PEEK-lined for high temperature, glass-lined steel (Pfaudler/De Dietrich), graphite-impregnated gaskets, and FGD-grade rubber linings.

**Q4 — a different property.** PP- and PE-lined pipe matches PTFE on inertness to many acids and fails on **service temperature and on permeation of chlorinated organics**; glass lining is superior on permeation (essentially zero) and fails on **thermal-shock fracture toughness**; PEEK is superior on creep and fails on hydrofluoric and concentrated sulphuric service. So the incumbent's criterion (permeability/solubility coefficient) and the alternative's (temperature rating, thermal shock, creep) are again *different numbers*.

**Endpoints — and this is where the project's existing data already pays off**

| Endpoint | Route | Role | Type | Molecular? | Data (VERIFIED) |
|---|---|---|---|---|---|
| **Gas/vapour permeability coefficient P of the liner, log₁₀ (cm³·cm)/(cm²·s·cmHg)** | BOTH | **decision-maker** | transport | Yes (repeat unit) | `polyVERSE/Other/Gas_permeability_solubility_diffusivity/master_transport_2025_08_13.csv`, 7,826 rows / **1,192 unique SMILES / 55 unparseable** / per-row property tag naming experiment vs simulation and the gas. Experimental permeability, fluorinated polymers per gas: **O₂ 758 rows/202 F-polymers (11 with ≥2 CF₂) · N₂ 743/201/10 · CO₂ 695/191/11 · CH₄ 620/185/10 · H₂ 524/133/5 · He 456/97/3.** One row per polymer per gas — no inflation. 5 source labels, per-row `source` column, Temp and Activity populated on all 7,826 rows. |
| **Solubility coefficient S, log₁₀ cc/(cc·cmHg)** — the blistering endpoint, and a *different* endpoint from P | BOTH | **decision-maker, and the one nobody separated** | thermodynamic | Yes | Same file: s_exp CO₂ 125 rows/24 F · O₂ 114/25 · N₂ 116/25 · CH₄ 121/24 · H₂ 36/10 · He 38/6. Thinner than P by 8× but entirely independent of it. |
| Diffusivity D, log₁₀ cm²/s | BOTH | nice-to-have (P = D·S) | transport | Yes | d_exp: N₂ 154/30 F · O₂ 153/28 · CO₂ 151/28 · CH₄ 146/28 · He 51/7 · H₂ 51/14 |
| HSP / χ distance to the process fluid | BOTH | nice-to-have | thermodynamic | Yes | as §3 — fluid side only |
| Liner creep / cold flow at flange load | PFAS-FREE-ROUTE | decision-maker for the alternative | mechanical | No | none |

**Structure hygiene, Rule 6.** 55 of 1,192 SMILES in the transport file are unparseable and the cause is specific and fixable: **the deposit uses single-letter bracket tokens `[d]`, `[e]`, `[g]`, `[t]` as R-group/attachment placeholders instead of `*`**, e.g. `CC6(C)CC4(CC(C)(C)c3cc2oc1c(C#N)c([g])c([t])c(C#N)c1oc2cc34)c5cc(O[d])c(O[e])cc56`. Four of the first five such records are fluorinated (CF₃-bearing polymers of intrinsic microporosity), so the loss is **biased toward the fluorinated subset**. This is the same class of defect as the chlorine-stripped permeability deposit in the brief, and it is recoverable by mapping those tokens, not by dropping the rows.

**Rule 5.** ASTM F1545's disclaimer stands as the brief has it. The decision-maker here is a quantity with units (P and S) and it is **not** route-biased: a PP liner and a PTFE liner are compared on the same barrer.

---

## 5. WIRE AND CABLE INSULATIONS (8) — previously unworked; the loss-tangent chain RUN TO ITS END, and it ends differently

**Q1.** FEP primary insulation and jacket in plenum-rated communications cable, PFA and ETFE hook-up wire, expanded-PTFE dielectric in low-loss coaxial and phase-stable RF cable, PTFE tape wrap in high-temperature appliance leads, and PVDF jacketing.

**Q2 — pushed past, three answers deep.** (i) Low permittivity, hence small cable diameter and high velocity of propagation. (ii) Low dielectric loss. (iii) The real selling point, as the brief has it: **loss that is low *and stable* across frequency, temperature and humidity** — a plenum cable is qualified once and must hold its insertion loss for thirty years in a damp ceiling void. (iv) And a fourth the brief did not reach: the halogen flame-quenching that lets FEP pass NFPA 262 at a wall thickness thin enough to fit the duct.

**Q3.** Ceramic-filled hydrocarbon laminate and cable dielectrics (Rogers RO4000-class chemistry), cyclic-olefin copolymer (Zeon ZEONEX/TOPAS), cross-linked polyethylene, LSZH polyolefin heavily filled with aluminium trihydroxide, polyimide tape, and air/foam-PE dielectrics.

**Q4 — and here the chain diverges from the brief's prediction.** The alternatives' problem is real: ATH- and ceramic-filled systems carry 40–60 wt % filler, which raises permittivity and, more damagingly, **takes up moisture at the filler–matrix interface**, so insertion loss drifts upward in service. The brief concludes that equilibrium water sorption in the dielectric is therefore the discriminating endpoint, that it is a partition coefficient, and that polyVERSE carries sorption data. **I checked, and the last clause is false in the way that matters.**

VERIFIED: `polyVERSE/Other/Solvent_Diffusivity_Sorption_MTL_NCM/master_uptake_sorption_dataset.csv` holds 2,277 rows over **46 unique polymers** and 56 solvents (a 49× crossing, not 2,277 structures — the brief's "140 of 2,277 structures unparseable" is a *row* count caused by **one** bad polymer SMILES repeated 140 times; the structural loss is 1 polymer in 46, not 140 in 2,277), 8 fluorinated polymers, and — decisively — **zero rows in which the solvent is water.** The solvent column's most frequent entries are methanol (388), toluene (336), ethanol (195), benzene (175), pentane (104). The NCOMMS twin `ML_uptake_sorption.csv` is 2,275 rows over the same 46 polymers and 8 fluorinated — a near-duplicate curation; **do not add them.** And the gas-transport file's water channels are as thin as the brief's transmission figure: **s_exp_H₂O 34 rows / 25 polymers / 1 fluorinated · p_exp_H₂O 36/27/1 · d_exp_H₂O 90/45/5 · s_sim_H₂O 45/45/4.**

**So the endpoint is right and the dataset does not exist.** The only deposit in the project with real depth on polymer water uptake is the anion-exchange-membrane set — and it is **the wrong physical regime**: AEM water uptake is driven by ionic-group hydration and runs 20–200 wt %, while a coax dielectric's moisture pickup is 0.01–0.5 wt % driven by backbone polarity. Fitting one to predict the other would be the Rule-1 error in a new costume. This belongs in the needs-a-descriptor-we-lack section, and I put it there.

| Endpoint | Route | Role | Type | Molecular? | Data |
|---|---|---|---|---|---|
| **Equilibrium water sorption in the dielectric, wt % at 23 °C / 50 % RH and at saturation** | BOTH | **decision-maker** | partition coefficient | **Yes** | **No dataset in the correct regime.** VERIFIED absent from polyVERSE solvent sorption (0 water rows), near-absent from gas transport (1 fluorinated polymer), and present only in the wrong regime in the AEM deposits. **This is the single most valuable gap in my branch.** |
| Relative permittivity at 10⁶–10⁹ Hz, per repeat unit | BOTH | decision-maker | dielectric | Yes | **Thin everywhere, and I checked all three candidates.** ThermoML: permittivity at various frequencies = **5 fluorinated compounds**; permittivity at zero frequency = 21 — small molecules, so a transfer base at best. The 4-block polymer dielectric table (`/home/claude/hunt/dl_diel/`) is dead for the structural reason already documented (no fluorine block). CRC permittivity of liquids, 61 fluorinated / 759 temperature-fit entries, is the only usable base and it is liquids. |
| Dissipation factor tan δ | BOTH | nice-to-have | dielectric | No — dominated by moisture, ionic residues, crystallinity, filler | none |
| Net heat of combustion, kJ/g (the NFPA 262 / plenum axis) | BOTH | **decision-maker, and it is the same endpoint as §2 and §3** | thermochemical | Yes | FAA TN97/8, PTFE anchored |
| Electron injection barrier, eV (high-voltage insulation, space-charge onset) | BOTH | nice-to-have | electronic | Yes | VERIFIED: `charge_injection_barrier.csv` 1,826 rows / 1,826 unique SMILES / 0 unparseable / **190 fluorinated, 72 with ≥2 CF₂**, DFT, **electron only** |

**Rule 7, filling a hole the brief flagged.** Kamal et al. (*J. Chem. Phys.* **154**, 174906) gives no test *n*. I can supply it: the two deposits behind that paper are local and counted. `bandgap_crystal.csv` = **236 rows / 236 unique SMILES / 35 fluorinated (15 with ≥2 CF₂)**, so the reported crystal-bandgap test RMSE 0.5 eV / R² 0.94 on an 80/20 split is **a test set of roughly 47 polymers**, of which about 7 would be fluorinated. `charge_injection_barrier.csv` = 1,826 rows, so the electron-injection 0.3 eV / R² 0.78 is on **roughly 365 polymers**. `bandgap_chain.csv` = **4,209 / 282 fluorinated / 104 CF2×2**, and the paper reports no chain-bandgap test metrics at all. The brief's "no hole barrier at all" is confirmed by the deposit: the only column is `eib`. Descriptors used: Polymer Genome fingerprints (hierarchical atomic/block/chain-level), per the paper's own method.

**Route bias, extended.** IPC-4103, NFPA 262 and UL 910 stand as the brief has them. I add: **electrical conductivity is the wrong direction for this category and the only deposit is doped conducting polymers.** VERIFIED: `Conductivity_electrical/dataset.csv` 398 rows / 226 polymers / **7 fluorinated polymers** (18 of 291 unique SMILES contain F, mostly triflimide-type *dopants*), target log₁₀ S/cm. It measures how well a polymer conducts; insulation needs the opposite, and volume resistivity is not in any deposit I opened.

---

## 6. PLASTIC AND RUBBER (29) + PRODUCTION OF PLASTIC AND RUBBER (56) — previously unworked; the 56-substance category is the biggest live find after Building

Treated together because the substances split by *function*, not by industry.

**Q1.** (i) **Fluoroelastomer polymer processing aids (PPAs)** at 200–1,000 ppm in LLDPE and mLLDPE blown and cast film — 3M Dynamar FX-5920A/FX-9613, Chemours Viton FreeFlow. (ii) **Fluorinated emulsifiers in fluoropolymer emulsion polymerisation** — PFOA, then GenX/HFPO-DA and ADONA, now surfactant-free routes. (iii) PTFE micropowder as a friction/slip additive in compounds. (iv) Mould-release agents and anti-blocking aids. (v) Fluoroelastomers as the rubber itself (category 29).

**Q2 — pushed past, and this is the category where the first answer is most misleading.** For PPAs the first answer is "lubricant". It is not a lubricant. The fluoroelastomer is **thermodynamically immiscible with the polyolefin melt**, so under extrusion it migrates to and wets the die land, forming a slip layer that converts the no-slip wall boundary condition into partial slip and eliminates sharkskin melt fracture. The purchased property is therefore **the magnitude of the thermodynamic incompatibility with the host melt, plus the ability to wet steel preferentially** — χ and interfacial tension, not viscosity. For the emulsifiers the purchased property is **a surfactant that lowers interfacial tension to stabilise a fluoropolymer dispersion while containing no abstractable hydrogen** (no chain transfer, hence no branching or molecular-weight loss in the growing fluoropolymer) — CMC *and* telogenicity, two properties, which is why hydrocarbon surfactants were never a drop-in.

**Q3.** PPAs → **Clariant AddWorks PPA 101 FG and PPA 122 G** (launched June 2025; PFAS-free and also free of inorganic, silicone and polysiloxane materials, per Clariant's own release), **Ampacet PROFLOW** range including the high-heat PROFLOW 1611, **Ingenia** non-PFAS process aids, plus PEG/PEO-based and hexagonal-boron-nitride routes. Emulsifiers → surfactant-free aqueous polymerisation and non-fluorinated hydrocarbon/siloxane emulsifiers.

**Q4 — a different property, and the vendors are explicit about which number they are defending.** Clariant's claim is stated as outcomes, not mechanism: it "matches or exceeds" conventional PPAs with neutral effect on optical and mechanical properties and **no negative impact on dyne level, sealability or coefficient of friction**. That list is the tell — the non-fluorinated PPAs work by the same migrate-and-coat mechanism with a smaller incompatibility contrast, so they need higher loadings, and the risk they are defending against is **surface-energy contamination of the film** (dyne level, i.e. wettability for printing and sealing) rather than melt fracture. So the incumbent's criterion is χ/interfacial tension and the alternative's criterion is **retained surface energy of the finished film**. Two endpoints, as predicted.

| Endpoint | Route | Role | Type | Molecular? | Data (VERIFIED) |
|---|---|---|---|---|---|
| **Flory–Huggins χ, additive against polyolefin melt at 190–230 °C** | BOTH | **decision-maker** | thermodynamic | Yes | **Dead on data, chain given in §3**: 58 polymers, zero fluorinated. |
| **HSP distance Ra, MPa^0.5, additive–host** | BOTH | decision-maker (the workable substitute for χ) | thermodynamic | Yes | 1,192 compounds / 67 fluorinated / 12 with ≥2 CF₂ — fluid side only |
| **Melt viscosity, Poise, at stated T, shear rate and Mw** | BOTH | nice-to-have (sets the processing window the PPA has to fix) | rheological | Yes with Mw/PDI as covariates | **Rule-4 claims confirmed and sharpened.** `melt_viscosity_dataset.csv`: **1,959 rows / 89 polymers / 84 references** — 22× inflation. **22 cells are copolymers written as two comma-joined SMILES strings in one cell, all silently unparseable.** Fluorinated: **11 unique SMILES, and 8 of those 11 carry ≥2 consecutive CF₂ — 50 rows.** That is the one deposit in this whole sweep whose fluorinated subset is genuinely PVDF/FEP/PTFE-class rather than CF₃-decorated. Small but on-chemistry. Per-row `Source`, `Aug` flag (0 = measured, 1 = augmented by fitting) — **a per-row measured/derived flag, which is rare and should be respected.** |
| **Surface tension / critical surface energy of wetting, mN/m** | BOTH | **decision-maker for the alternative** (dyne level) | interfacial | Yes | ThermoML surface tension: 216 fluorinated compounds, citation per data point, NIST open licence — **and nobody has checked it against this endpoint. It is the right quantity for the Clariant criterion.** |
| **CMC, mol/L, and surface tension at CMC** | PFAS-ROUTE and PFAS-FREE-ROUTE | decision-maker for emulsifier replacement | interfacial | Yes | SurfPro (already in hand, `/home/claude/dl/surfpro/`) — the match for this endpoint; the brief does not record it being checked against emulsifier replacement |
| Telogenicity / chain-transfer constant of the emulsifier | PFAS-ROUTE | decision-maker, and why hydrocarbon surfactants fail | kinetic | Yes in principle | No dataset. **Needs a descriptor the platform lacks only in the sense that no data exists** — the quantity itself is molecular. |

**Rule 5.** PFAS-ROUTE and PFAS-FREE-ROUTE both measurable on the same numbers here (χ/Ra, mN/m), so these endpoints are **not** route-biased — unusual and valuable.

---

## 7. RESINS (11) — previously unworked; LIVE, with one genuinely rich fluorinated dataset and a warning about it

**Q1.** The fluoropolymer resins sold as resins rather than as parts: PVDF (Arkema Kynar, Solvay Solef) as Li-ion cathode binder and as architectural coating resin; **FEVE resins** (AGC Lumiflon) for field-applied and factory coatings; **amorphous perfluoropolymers** (Chemours Teflon AF, AGC CYTOP) for optical cladding, antireflective layers and gas-separation membranes; PTFE dispersions and micropowders; fluorinated epoxy and cyanate-ester resins for microelectronics.

**Q2 — pushed past.** For the amorphous grades the first answer is "chemical resistance", which is beside the point: they are bought for **the lowest refractive index of any melt- or solution-processable polymer (n ≈ 1.29–1.34) combined with optical transparency into the UV and solubility in fluorinated solvents** — a simultaneous low-n, low-absorption, high-free-volume combination nothing else reaches. For FEVE the purchased property is a **non-UV-absorbing fluorinated backbone that is nonetheless soluble and crosslinkable at ambient cure** (see §9).

**Q3.** Low-n optical: silicone and fluorinated acrylate cladding resins, nanoporous silica, sol-gel. Binders: PVDF → CMC/SBR aqueous binders, polyacrylic. Coating resins: FEVE → polyester/polyurethane/SMP (§9).

**Q4 — a different property.** Silicone cladding reaches n ≈ 1.40 but fails on **thermo-optic coefficient and on adhesion**; aqueous CMC/SBR binders match PVDF on adhesion and fail on **electrolyte swelling and oxidative stability at high cathode potential**. So the incumbent's criterion is refractive index and the alternative's is swelling/electrochemical stability — different endpoints again.

| Endpoint | Route | Role | Type | Molecular? | Data |
|---|---|---|---|---|---|
| **Refractive index at 589 nm, per repeat unit, dimensionless** | BOTH | **decision-maker** | optical | **Yes (Lorentz–Lorenz: molar refraction and molar volume, both additive)** | **The richest-looking fluorinated polymer set I found, and it needs a Rule-2 warning.** `PolymerBenchmark2026/Datasets/task3_complexity/alternating_refractive_index.csv`: VERIFIED 2,546 rows / **2,546 unique PSMILES / 0 unparseable / 2,236 with nF>0 (88 %) / 589 with ≥2 consecutive CF₂**, n range 1.201–1.986, MD-derived, with published 5-fold `legacy_test_fold` assignments (638/567/482/456/403). **But the fluorine is decorative.** Median repeat unit is **98 heavy atoms**; only 69 of 2,546 have F/heavy-atom > 0.2 and only **2** exceed 0.3; and mean n is **identical** for the fluorinated and non-fluorinated halves (1.5709 vs 1.5751). So nF>0 **over**-counts here as badly as it under-counts elsewhere. Verdict: a first-class *architecture-extrapolation* testbed for the endpoint, and **not** a fluoropolymer refractive-index set. For actual low-n fluoropolymers the only base is CRC organic refractive index (196 fluorinated small molecules) as a transfer set. |
| Cohesive energy density / HSP (electrolyte and solvent swelling of the binder) | BOTH | decision-maker for the alternative | thermodynamic | Yes | CED 294/43 F; HSP 1,192/67 F |
| Ring-opening polymerisation enthalpy, kJ/mol | PFAS-FREE-ROUTE | nice-to-have | thermochemical | Yes | **Confirmed irrelevant to PFAS, with the chain**: `ROP-enthalpy-data-long.csv` 459 rows / 193 polymers / 377 unique SMILES / **zero fluorinated**, per-row `source` = expt or dft. Fluoromonomers do not polymerise by ROP; this is not a curation failure, it is chemistry. Dead for this platform, and correctly so. |
| Atomization enthalpy, IP, EA | — | nice-to-have | electronic/thermochemical | Yes | VERIFIED and consistent with the brief: atomization 390/54 F (24 CF2×2); **IP 370/51 F; EA 368/51 F** — and both READMEs state DFT. Any record calling them experimental is wrong, as the brief says. |

**Rule 7, PolymerBenchmark2026 — and a correction to "nearly free credibility".** The benchmark's four-task protocol covers **only** Cp, Cv, density, refractive index, Rg, Tg, EA and IP. It has **no T_d, no LOI, no permeability, no dielectric task.** So reporting on its folds is free credibility *if and only if* your endpoint is refractive index or Tg. The published baselines I counted from `task4_all_model_scores.csv` (EA, eV, architecture-held-out):

| model | ID alternating (n=611, 5 folds) | ID homopolymer (n=37, 5 folds) | OOD block (n=18,414, **1 fold**) | OOD random (n=18,414) |
|---|---|---|---|---|
| Chemprop | **0.0578 ± 0.0038** | 0.286 ± 0.037 | **0.164** | 0.113 |
| Periodic graph | 0.0679 ± 0.0018 | 0.295 ± 0.039 | 0.489 | 0.438 |
| RDKit RF | 0.156 ± 0.010 | 0.518 ± 0.101 | 0.581 | 0.536 |
| polyBERT | 0.161 ± 0.006 | 0.371 ± 0.058 | 0.531 | 0.494 |

Caveats to carry: the ID homopolymer test fold is **37 compounds** — far too small to separate models; and every OOD number is from **a single fold** (no spread reported), so the 3–7× ID→OOD degradation is directionally solid and numerically soft. Training source `legacy_train.csv` = 5,855 rows / 5,834 unique / 1 unparseable / **1,475 fluorinated but only 21 with ≥2 CF₂** — aromatic-F, not fluoropolymer. Code and folds in-repo; corpus tracked for the small sources, generated for the large ones.

---

## 8. NUCLEAR INDUSTRY (named in the paper, no SI sheet) — the brief's "strong fit, empty label side" CONFIRMED, and the asymmetry named

**Q1.** PTFE and PCTFE (Kel-F 81, Neoflon) gaskets, valve seats, bellows and sight-glass seals in UF₆ and elemental-fluorine service; PFPE lubricants (Fomblin, Krytox) in gas-centrifuge and enrichment-plant bearings and vacuum pumps; PTFE-lined piping in reprocessing; fluoropolymer cable insulation inside containment; ion-exchange membranes (Nafion) in tritium and hydrogen-isotope separation.

**Q2 — pushed past, and the push is the whole finding.** The first answer is "inertness". The operative *industry rule* is sharper and cruder: **fully fluorinated, no C–H bonds**, because any abstractable hydrogen initiates runaway fluorination in F₂/UF₆ service. That rule is a binarisation of a bond-strength threshold — and recording that is as far as Rule 0 permits me to go, so I go no further and make no mechanistic claim. The number of C–H bonds per repeat unit is trivially computable from a SMILES, which is exactly why this endpoint is **route-biased by construction**: "zero C–H" is a specification written around the incumbent, and any candidate that is not perfluorinated fails it by definition, not by performance.

**Q3.** For fluorine service: metals (nickel, Monel 400, aluminium bronze) and inorganic seals (alumina, graphite-free carbon, metal C-rings) — i.e. **the replacement is to leave polymers altogether.** For in-containment cable and seals: radiation-crosslinked polyolefin, EPDM, polyimide (Kapton), silicone.

**Q4 — a different property, and it inverts the ranking completely.** PTFE is among the **worst** polymers under ionising radiation — it loses mechanical integrity at doses where crosslinking polyolefins and polyimides are barely affected, and it embrittles with chain scission and HF/CF₄ evolution. So inside containment the fluoropolymer's advantage reverses and the replacement wins on the very axis the incumbent was chosen for elsewhere. **This is a new asymmetry to add to the brief's list: chemical fluorination resistance against radiation tolerance — PTFE near-perfect on the first, near-worst on the second; crosslinked PE and polyimide the exact mirror.**

| Endpoint | Route | Role | Type | Molecular? | Data |
|---|---|---|---|---|---|
| C–H bonds per repeat unit (count) | PFAS-ROUTE | decision-maker as the industry actually uses it | structural | Yes, trivially | **Route-biased by construction — do not propose it as a screening endpoint.** It cannot rank candidates, only reject non-fluoropolymers. |
| **Radiation chemical yield of scission and crosslinking, G(S) and G(X), events per 100 eV** (equivalently dose to 50 % elongation retention, kGy) | BOTH | **decision-maker** | radiation-chemical | Yes in principle (per repeat unit) | **No open, structured, SMILES-keyed dataset exists.** Confirmed: the IAEA coordinated research project announced March 2026 to build a polymer-irradiation ML model has **nothing deposited** — the public record is announcement coverage (`https://www.iaea.org/node/113540`, ANS 2026-03-26). This is the clean label-side gap the brief identified and it remains open. |
| OH⁻ conductivity, IEC, water uptake, swelling (the membrane sub-use) | BOTH | decision-maker | transport/thermodynamic | Yes | the AEM deposits in §9 — the one place in the project where a fluorine-free *designed replacement* dataset already exists |

Confidence: VERIFIED for the data absence, REPORTED for the asymmetry.

---

## 9. BUILDING AND CONSTRUCTION (62 — the heaviest category) — previously unworked; LIVE, with the purest route-biased standard found in this sweep

**Q1 — five distinct sub-uses, and they generate different endpoints.**
(i) **PVDF (70 % Kynar-class) and FEVE (Lumiflon) architectural coil and spray coatings** on aluminium and steel facades, window frames and roofing.
(ii) **PTFE-coated glass-fibre and ePTFE architectural membrane** for tensile roofs (Birdair Sheerfill, Saint-Gobain).
(iii) **PTFE sliding surfaces in bridge bearings and expansion joints** (pot bearings, PTFE/stainless sliding plates).
(iv) **Side-chain-fluorinated acrylate and silane water/oil repellents** on concrete, natural stone, facade textiles and awnings.
(v) Fluorinated surfactants as levelling, wetting and defoaming aids in architectural paints and self-levelling flooring; PFAS in sealants and construction adhesives.

**Q2 — pushed past, per sub-use.**
(i) First answer: "the C–F bond is strong". The industry's own published reasoning is exactly that — AkzoNobel's coil-coating whitepaper credits a C–F bond energy of 484 kJ/mol against a maximum solar photon energy of 411 kJ/mol, plus the chain's helical conformation. **I record that as the published incumbent's descriptor and make no mechanistic claim of my own, per Rule 0.** What I will say is that the chain does not stop there, because FEVE makes the same C–F claim and still differs from PVDF on flexibility and impact, while SMP fails specifically by **chalking** — pigment exposure through binder erosion. Chalking is photo-oxidative loss of binder at the surface, so the quantity that separates these resins is **how much of the 300–400 nm solar window the binder absorbs**, i.e. molar absorptivity per repeat unit in the terrestrial UV, not a bond energy.
(ii) The membrane is bought for **surface energy low enough to self-clean in rain** plus non-combustibility of the coated assembly.
(iii) Friction and wear again, at very low sliding speed and very high contact pressure.
(iv) **Critical surface tension of wetting** low enough to repel both water and oils — the only sub-use where the fluorine is doing straightforwardly interfacial work.

**Q3.** (i) FEVE (fluorinated but a different route), high-durability polyester, silicone-modified polyester (SMP), polyurethane, super-durable powder coatings; (ii) PVC-coated polyester and ETFE film (ETFE is still PFAS); (iii) PTFE-free bearings using UHMWPE discs (MSM/Maurer sliding material) — a real, deployed PFAS-free substitution in bridge bearings; (iv) silane/siloxane and non-fluorinated hydrophobic acrylic sealers (oleophobicity is the capability that is lost).

**Q4 — a different property, with numbers.** SMP is **harder and more scratch-resistant than PVDF once cured** and **chalks and fades faster**, especially in saturated and dark colours; polyester has moderate UV resistance and limited flexibility; FEVE is a thermoset, so it resists scratching and is **less flexible and less impact-resistant than PVDF** — which matters because coil coating is applied flat and then roll-formed, so the coating must survive a bend. So the incumbent is specified on retained gloss and colour, and the alternatives beat it on hardness and lose on formability — again two different numbers.

**Rule 5 — and this is the purest route-biased standard in my branch.** **AAMA 2605 is route-biased by construction, not by threshold.** Its own tiering is written by resin class — the superior tier is described as "typically 70 % PVDF or FEVE" — and only then by acceptance numbers: 10-year South Florida exposure, colour change under 5 ΔE (ASTM D2244), **chalk rating ≥ 8 (ASTM D4214 — ordinal)**, gloss loss ≤ 50 % over 10 years, 4,000 h humidity, 2,000 h cyclic corrosion (ASTM G85 Annex A5). AAMA 2604 is explicitly the SMP tier (5-year, gloss loss ≤ 30 %, 3,000 h humidity) and AAMA 2603 the polyester/acrylic tier (1-year, 1,500 h). A standard whose *tiers are named after the incumbent resins* cannot be used to rank a novel candidate at all. And note the trap in the one quantity that has units: ΔE after 10 years is a **system** property of pigment + binder + film thickness, not a repeat-unit property — so even the continuous acceptance number here is route-biased, which is precisely the brief's "a quantity with units usually is not, but not always."

| Endpoint | Route | Role | Type | Molecular? | Data |
|---|---|---|---|---|---|
| **Molar absorptivity of the repeat unit across 300–400 nm, L·mol⁻¹·cm⁻¹** (the chalking/weathering discriminator) | BOTH | **decision-maker** | photophysical | **Yes — TD-DFT computable** | **No dataset found.** This is a new endpoint proposal, not a re-derivation; nothing in the project carries polymer UV absorption spectra. UNCERTAIN on availability, REPORTED on the reasoning. |
| **Critical surface tension of wetting / surface free energy, mN/m** | BOTH | **decision-maker for sub-uses (ii) and (iv)** | interfacial | Yes | SurfPro and ThermoML surface tension (216 fluorinated compounds, citation per point, NIST open licence) — the right quantities, **not yet checked against this endpoint by anyone** |
| **Equilibrium water uptake, wt %, and swelling ratio, %** | BOTH | decision-maker for the sealer/membrane sub-uses | thermodynamic | Yes | **The live find of this category — see below** |
| Gloss retention %, ΔE, chalk rating | BOTH | — | weathering test | No | **Route-biased; do not propose.** Chalk rating is ordinal; ΔE is a system property. |
| Friction/wear in bridge bearings | BOTH | decision-maker for sub-use (iii) | tribological | **No — same crystallinity/morphology descriptor as §1** | none |

### The live dataset: polymer water uptake and swelling, with per-row provenance

`polyVERSE/Other/Anion_Exchange_Membranes/` (Schertzer, Gupta & Ramprasad, SALSA, arXiv:2609.22210), joined on DOI + Sample Name. **VERIFIED, all counts mine.**

Three numbers: **9,535 records / 586 samples (600 chemistry rows) / 121 references.**

| property | rows | samples | fluorinated samples | references | fluorinated rows |
|---|---|---|---|---|---|
| OH⁻ conductivity, mS/cm | 4,936 | 503 | 86 | 115 | 776 |
| IEC, meq/g | 1,365 | 508 | 93 | 111 | 172 |
| **Water uptake, wt %** | **1,291** | **479** | **84** | **110** | **215** |
| **Swelling ratio, %** | **1,149** | **414** | **69** | **90** | **180** |
| Tensile strength, MPa | 322 | 259 | 56 | 68 | 58 |
| Elongation at break, % | 301 | 250 | 56 | 64 | 58 |
| Young's modulus, MPa | 171 | 152 | 52 | 38 | 54 |

Structures: **394 unique SMILES across 4 repeat-unit and 3 additive slots, exactly 1 unparseable (a literal `0`), 49 fluorine-containing — 6 with ≥2 consecutive CF₂ and 32 CF₃-bearing**, i.e. the fluorinated chemistry is predominantly hexafluoroisopropylidene (bisphenol-AF) and perfluorobiphenyl aromatics, **lightly fluorinated rather than PFAS-like**. 131 of 600 chemistry rows carry fluorine.

**Rule 1 provenance, per row, and the traps I found:** per-row `DOI`, `Sample Name`, `batch` (SALSA 5,193 / original 4,342), `source kind` and `source name` naming the table or figure the value came from — but **`source kind` is blank on 4,500 of 9,535 rows** (all `original` rows plus some SALSA), so provenance is per-row for 53 % and dataset-level for the rest. Measurement conditions carry **assumed defaults disguised as values**, marked by a ` Not Found` suffix: **rh(%) 4,986 rows · time(h) 3,450 · solvent type 3,389 · solvent molarity 3,339 · degradation-test temperature 3,086 · property-test temperature 2,041.** That is the same class of defect as the brief's bin-median `HalfLife.Hours` and the 250-of-772 bin surrogates — half this file's conditions are imputed defaults, and anyone conditioning a model on RH will be fitting an assumption. **211 `value` cells are non-numeric strings carrying uncertainty** (`14.6 ± 0.92`). The chemistry file carries a `confidence` column: **447 samples at 1.0, 120 at 0.5, 31 at 0.0** — the 31 zero-confidence samples cannot be structurally represented at all and must be dropped, not imputed. **339 of 9,535 data rows match no chemistry row**, so they have no structure. And per the README, unused repeat-unit and additive slots are filled with the **placeholder `*CC*` at composition 0** — a polyethylene-looking repeat unit that is not chemistry; any featuriser that reads slots without reading compositions will inject spurious PE.

Companion deposit, and it is the one that matters most for the platform's purpose: `Conductivity_anionic_water_uptake_swelling/AEM_anion_conductivity_WU_Swelling.csv` accompanies **"AI driven design of fluorine-free polymers for sustainable and high-performance anion exchange membranes"** (Schertzer et al., *J. Mater. Inf.* 2025) — **an explicit PFAS-replacement design paper with its data released.** VERIFIED: 1,018 rows, **63 unique polymer keys** (16× inflation), 103 unique repeat units, **0 unparseable, 15 fluorinated repeat units, 14 fluorinated polymer keys**; WU 346 rows (51 fluorinated), swelling 213 (39), OH⁻ conductivity 459 (124); per-row Temp, RH, and an `lw` flag separating liquid water (807) from vapour (211). No DOI column — provenance is dataset-level. Label balance n/a (all continuous).

**Verdict:** water uptake and swelling ratio are **live, molecular, buildable endpoints with 69–84 fluorinated samples and real per-row provenance** — comfortably above the Rule-2 floor. Decision-maker for the membrane and sealer sub-uses. **Not transferable to the §5 dielectric moisture question**, for the regime reason given there. Confidence VERIFIED.

---

# Dead verdicts OVERTURNED

1. **Machinery and equipment — partially.** Friction and wear were killed as "not endpoints". The correct verdict is **real endpoint, not a repeat-unit property**, with the missing descriptor named (crystallinity + lamellar morphology). Overturned as a *classification error*; the data verdict stands. Chain in §1.
2. **Flame retardants — overturned.** The sweep stopped at ηc and LOI. Running Q2 properly on KPFBS gives three molecular endpoints the sweep never considered (salt T_d, conjugate-acid pKa, hydrolytic inertness), and running it on ηc's own numerator gives **net heat of combustion, kJ/g**, a repeat-unit thermochemical quantity with a **PTFE anchor (6.68 vs 47.74 kJ/g for PE)** in a 47-polymer FAA source nobody had opened. Chain in §2.
3. **Aerospace — overturned.** The sweep treated it as one use. Four sub-uses give four endpoint families, and the oxygen-service sub-use lands on **the same heat-of-combustion endpoint as flame retardants** — a cross-category consolidation the sweep's per-category method could not produce. Chain in §3.
4. **Water-vapour transmission → equilibrium sorption — the brief's own overturn, now resolved and corrected.** Sorption *is* a different quantity from transmission, and the brief is right that the question was never asked. But the answer is not the one expected: polyVERSE solvent sorption contains **zero water rows**, its 2,277 rows are 46 polymers, and the only deep polymer-water-uptake data in the project is in the wrong physical regime. **Endpoint overturned as live; the data claim overturned as false.** Chain in §5.
5. **PolymerBenchmark2026 "nearly free credibility" — qualified.** True for refractive index and Tg; the benchmark has no T_d, LOI, permeability or dielectric task, so for most endpoints in my branch the folds are unavailable. §7.

# Dead verdicts CONFIRMED, with chains

1. **χ parameter — dead, and irreparably.** 1,586 rows = 58 polymers × 140 solvents, 10 references, **zero fluorinated polymers**. Q1–Q4 says χ is the *decision-maker* for PPA replacement (§6), so this is the most painful confirmed death in my branch: the right endpoint with no fluorinated rows anywhere. Only a new deposit fixes it.
2. **AM_hardness — dead, and the stated reason was too generous.** Not just "no structure column": the 56,820 rows are **inorganic crystal and alloy compositions**, zero containing fluorine, with 5× model-replication inflation. Wrong material class. §1.
3. **The 4-block polymer dielectric table — dead for the structural reason already on record** (no fluorine among the seven blocks). I opened nothing that changes it. §5.
4. **ROP enthalpy — dead, and correctly so.** 459 rows / 193 polymers / zero fluorinated, because fluoromonomers do not polymerise by ring-opening. A chemistry fact, not a curation gap. §7.
5. **Electrical conductivity — dead and pointing the wrong way.** 398 rows / 226 polymers / 7 fluorinated, and it measures conduction in *doped* polymers when insulation needs volume resistivity. §5.
6. **MaCFP — dead on chemistry, useful on noise.** PMMA and Wood only; keep it as a reproducibility-floor source. §2.
7. **MCC heat release capacity data — dead on fluorine.** DOT/FAA/AR-01/117 Table 1 is 14 polymers, **no fluoropolymer**. §2.
8. **tan δ — confirmed unmodelable as measured**, and the brief's replacement endpoint is confirmed as the right question. §5.

# Endpoints that are real but need a descriptor the platform lacks — the most valuable section

| Endpoint | Category | Descriptor the platform lacks, named |
|---|---|---|
| Steady-state dynamic coefficient of friction; specific wear rate mm³/(N·m) | Machinery, Building (bridge bearings), Music instruments (brief's branch) | **Degree of crystallinity and lamellar crystal habit / transfer-film-forming morphology of the semicrystalline fluoropolymer.** Structural but invisible to a SMILES. This is the single descriptor that would unlock the largest number of killed endpoints across the whole project. |
| Melt elasticity / fibrillation propensity of an anti-drip or processing additive | Flame retardants, Production of plastic and rubber | **Molecular weight distribution plus shear-history-dependent fibrillation**, i.e. a processing-state descriptor. No molecular representation exists. |
| Compressive creep modulus at 10⁷ s | Machinery, Pipes/liners | **Free volume and entanglement density** (the alternative's criterion, never the incumbent's — so the platform cannot currently evaluate the PFAS-free route on its own terms). |
| **Equilibrium water sorption in a low-polarity dielectric, 0.01–0.5 wt % regime** | Wire and cable, Resins, Building | **Not a missing descriptor — a missing dataset, and the regime boundary is the finding.** The quantity is a molecular partition coefficient; the only deep polymer water-uptake data in the project (AEM, 479 samples) is ionomer hydration at 20–200 wt %. Bridging them needs an ionic-content descriptor so the model knows which regime it is in. Highest-value gap in my branch. |
| Molar absorptivity of the repeat unit across 300–400 nm | Building and construction (62 substances — the heaviest category) | **A polymer UV absorption spectrum, or TD-DFT excited-state output.** Molecular and computable; simply absent. This is the endpoint that would replace an ordinal chalk rating with a quantity. |
| Radiation chemical yield G(S)/G(X), events per 100 eV | Nuclear, Aerospace | **No descriptor and no dataset.** IAEA CRP announced March 2026, nothing deposited. Clean greenfield. |
| Thermal decomposition onset T_d of a small-molecule additive | Flame retardants | Quantity is molecular; **no open small-molecule TGA deposit identified.** polyGNN's T_d is a polymer property on an unreleased corpus. |
| Telogenicity / chain-transfer constant of a polymerisation surfactant | Production of plastic and rubber | Quantity is molecular; no dataset. |
| Volume resistivity, Ω·cm | Wire and cable | No deposit anywhere in the project; the one conductivity file measures the opposite. |

# New asymmetries to add to the project's list

- **Chemical fluorination resistance vs radiation tolerance.** PTFE near-perfect on UF₆/F₂ service, near-worst of all polymers under ionising radiation; crosslinked PE and polyimide the exact mirror. Neither material is ever graded on the other's axis. (§8)
- **Mass-basis vs oxygen-basis heat of combustion.** PTFE beats PE 7× per gram (6.68 vs 47.74 kJ/g) and only 1.25× per gram of oxygen consumed (10.44 vs 13.01 kJ/g-O₂). Choosing the denominator chooses the winner. (§2)
- **Melt-fracture elimination vs retained film surface energy.** Fluoroelastomer PPAs are specified on the first; the PFAS-free replacements' vendors defend the second (dyne level, sealability, COF). (§6)
- **Weathering gloss retention vs formability.** PVDF specified on the first, FEVE and SMP better on hardness and worse on roll-forming. (§9)

# Could not reach — exact URLs

- `https://fire.tc.faa.gov/pdf/01-31.pdf` (Walters & Lyon, DOT/FAA/AR-01/31) — proxy `connect_rejected, HTTP 403` on both `curl` and host allow-list. Readable only through WebFetch; **still not digitised.**
- `https://fire.tc.faa.gov/pdf/01-117.pdf` (DOT/FAA/AR-01/117) — same block. Table 1 contents read via WebFetch (14 polymers, no fluoropolymers) but not downloadable.
- `https://rosap.ntl.bts.gov/view/dot/90175/dot_90175_DS1.pdf` (DOT/FAA/AR-TN97/8, 47 polymers with PTFE) — WebFetch reads it, `curl` gets `CONNECT tunnel failed, response 403`. **Worth getting onto the allow-list: this is the digitisable heat-of-combustion source.**
- `https://arxiv.org/pdf/2504.00223` — polymer flammability ML (flammability index + cone-calorimeter outputs, POLYCOMPRED/MatVerse). Abstract says the experimental set was augmented with **Synthetic Data Vault synthetic polymers**; no dataset, code, split, metrics or *n* disclosed on the abstract page. PDF not read. UNCERTAIN; flagged because a synthetic-augmented flammability set is exactly the kind of deposit that would look like 32,464 rows of real data.
- polyGNN corpus and polyBERT's LOI/T_d training data — unreleased, as the brief states; confirmed absent from the local polyVERSE clone by exhaustive file listing.
- `reports/27_thermoml_compounds.csv` — **not present anywhere on this filesystem** (searched `/`). The ThermoML figures in the brief could not be re-opened, so every ThermoML count I quote is taken from the brief at REPORTED, not VERIFIED. Someone should re-locate that file before it is cited further.

# Licences, for the record

polyVERSE is under a "General Public Use License Agreement" naming GTRC with non-commercial terms, and **the licence covers the data, not only the code** — so every count in §4, §5, §6, §7 and §9 drawn from it inherits that restriction. PolymerBenchmark2026 ships its own LICENSE, NOTICE and DATA_PROVENANCE.md in-repo (unread by me — worth a look before publishing on its folds). The HSP dataset's licence I did not establish; the hspipy package is separately licensed. ThermoML is NIST open licence per the brief.
