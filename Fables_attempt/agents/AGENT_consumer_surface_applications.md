# Endpoint chart — Consumer, surface and material applications (PFAS and PFAS-free)

**Verification status up front.** Outbound `curl` in this session is restricted to a narrow allowlist: `raw.githubusercontent.com` works, but `pmc.ncbi.nlm.nih.gov`, `pubs.acs.org`, `ncbi.nlm.nih.gov`, `zenodo.org` and `huggingface.co` all return proxy 403 (`connect_rejected`). So I opened SurfPro and HSP directly (VERIFIED), but **the NRL SI XLSX could not be downloaded — the open action on counting its fluorinated subset remains open and needs `pmc.ncbi.nlm.nih.gov` + `huggingface.co` allowlisted.** WebFetch reached everything else, so paper-level facts are REPORTED.

## File-level verification (what I actually opened)

**SurfPro** `data/surfpro_literature.csv` (VERIFIED, 1,503 rows = 1,503 unique SMILES, CC BY-NC-SA 4.0):

| endpoint | compounds with a value | of which fluorinated (≥1 F) |
|---|---|---|
| pCMC | 1,359 | 50 |
| γ_CMC (AW_ST_CMC) | 932 | 18 |
| Γ_max | 700 | 18 |
| A_min | 679 | 18 |
| Π_CMC | 707 | **6** |
| pC20 | 636 | **6** |

- Fluorinated: **51 at ≥1 F, 49 at ≥5 F** — confirms the brief exactly. Types: 21 non-ionic, 18 anionic, 4 cationic, 4 gemini cationic, 4 mixture.
- **References: 189 distinct DOIs across the seven `Ref_*` columns (matches the brief), 193 across the two `SubRef_*` columns, 271 in union.** The paper itself claims 1,624 entries from 223 sources ([Digital Discovery d4dd00393d](https://pubs.rsc.org/en/content/articlehtml/2025/dd/d4dd00393d)) — i.e. the published CSV is a subset of the described database. Paper also notes only 647 structures have all properties. Zenodo mirror: [10.5281/zenodo.14931937](https://zenodo.org/records/14931937).
- **New finding that matters: the entire fluorinated subset traces to only 17 distinct references**, and for Π_CMC/pC20 there are just 6 fluorinated compounds. SurfPro's fluorinated tail is far thinner per-endpoint than the headline "51" suggests.

**HSP** `data/HSP_SMILES.csv` (VERIFIED, MIT licence): 1,192 rows, 1,161 unique SMILES, columns `Unnamed: 0, al (name), CAS, smiles, δD, δP, δH`. Fluorinated: **67 at ≥1 F** (brief said 63), 38 at ≥3 F (matches), 18 at ≥5 F. No provenance column; values are literature/handbook HSP, which are themselves *fitted to solubility-sphere observations*, not directly measured → provenance is **derived-from-measurements, untagged**.

**PolyOmics (new find, not in the brief — the single biggest open-data item in my domain).** [HF dataset card](https://huggingface.co/datasets/yhayashi1986/PolyOmics), **CC BY 4.0**, from [RadonPy](https://github.com/RadonPy/RadonPy), described in [arXiv 2511.11626](https://arxiv.org/pdf/2511.11626). 125,658 isotropic-amorphous polymers, 97.9 GB, >7.3 M entries; **`PFAS.csv` = 3,821 PFAS-related structures** (the paper's Fig. 3e says 1,616 PFAS compounds — unreconciled discrepancy, flagged). Per-record columns include `tg`, `density`, `sp_total/sp_vdw/sp_ele` (solubility parameters), `refractive_index`, `abbe_number_sos`, `static_dielectric_const`, `thermal_conductivity`, **and `qm_homo`, `qm_lumo`, `qm_dipole_*`, `vdw_volume`, `mol_weight`**. All MD/DFT-computed (provenance uniform, tagged at dataset level: PolyOmics = computational, PoLyInfo = experimental and non-redistributable). Confidence REPORTED — download blocked by egress policy.

---

## 1. FIREFIGHTING FOAMS

**1.1 Spreading coefficient on cyclohexane, S = γ_fuel − γ_sol − γ_IFT, ≥3 dyn/cm (MIL-PRF-24385F Table 1)**
Why: the one film-formation acceptance gate the US Navy spec still enforces numerically. **PFAS route only.** I verified against the spec text ([MIL-F-24385F](https://cdn.toxicdocs.org/85/85EMQ6eoR34RkE5e7agRb0wMy/85EMQ6eoR34RkE5e7agRb0wMy.pdf)) that the **current revision carries no numeric limit on surface tension or interfacial tension** — the 18 dyn/cm γ cap was the 1969 original and the 5 dyn/cm IFT figure likewise. Only S≥3 survives. Type: formulation-level (a *derived* quantity needing three measurements, one of them two-body). ML: **YES-WITH-CAVEATS** — only as the sum of three sub-predictions; error compounds, and S is a small difference of large numbers. Open data: none for S per surfactant; NRL DB is the only source of the IFT leg. Provenance: measured (NRL). Incumbent: none published. Seven DFT models: **none of the seven** (logKow WEAK as an oleophilicity proxy for the IFT leg). **Verdict: BACKLOG** — defensible only for the legacy PFAS route. Confidence VERIFIED (spec), REPORTED (data).

**1.2 Equilibrium surface tension at CMC, γ_CMC (mN/m), 3%/6% solution at 23 °C**
Why: sets the γ_sol term in S and foam wetting. **Both routes** — F3 foams must hit ~20–25 mN/m where AFFF reaches 15–17, so the F3 target is a *different, looser* number compensated by viscosity/sealing. Type: single-molecule (at fixed T, dilution above CMC). ML: **YES**. Open data: SurfPro, 932 compounds / 18 fluorinated / CC BY-NC-SA 4.0 (**non-commercial — a real constraint if the platform is ever monetised**); NRL DB 126 materials with γ-vs-c curves, 161 γ measurements. Provenance: **measured, with per-value DOI** (SurfPro's strongest feature). Incumbent: SurfPro AttentiveFP ensemble, MAE 2.31 / RMSE 3.41 mN/m, learned graph representation; ECFP-2048 + RF baselines were materially worse. Seven: dipole INDIRECT (polar-head contribution), logKow INDIRECT (chain hydrophobicity), logKaw WEAK, others NONE. **Verdict: PURSUE-IF** (licence + only 18 fluorinated labels). VERIFIED.

**1.3 CMC / pCMC (log10 mol/L)**
Why: use-concentration and cost; fluorosurfactants reach CMC at ~10–100× lower concentration. Both routes. Type: single-molecule. ML: **YES** — the best-served endpoint in the whole domain. Open data: SurfPro 1,359 / 50 fluorinated; NRL 130 materials; [temperature-dependent set](https://ar5iv.labs.arxiv.org/html/2403.03767) 1,377 points / 492 surfactants / 0–90 °C (test data on GitHub, **training set is BASF property, not public**, licence unstated). Provenance: measured, per-value DOI in SurfPro; untagged in the GNN repos. Incumbent: strong — SurfPro MAE 0.24 / RMSE 0.35 log units; [Brozos GNN](https://ar5iv.labs.arxiv.org/html/2401.01874) STL+ensemble RMSE 0.28 on 429 substances; temperature-aware GNN R² 0.94–0.97. **The incumbent is not weak here.** Seven: logKow **INDIRECT-strong** (CMC is governed by hydrophobic transfer free energy; logKow is the canonical proxy), dipole WEAK, rest NONE. **Verdict: BACKLOG** — incumbents already good and his features add little. VERIFIED.

**1.4 Dynamic surface tension at 50–200 ms surface age (max-bubble-pressure)**
Why: foam generation happens in milliseconds; equilibrium γ is the wrong number. Both routes; F3 surfactants (siloxanes, APGs) have very different adsorption kinetics, so this is where F3 most often fails. Type: single-molecule × concentration (diffusion-limited adsorption). ML: **YES-WITH-CAVEATS** — physically tractable (Ward–Tordai from Γ_max, A_min, C20) but there is **no open compilation of dynamic γ(t) curves**; [IAFSS fss_8-719](https://publications.iafss.org/publications/fss/8/719/view/fss_8-719.pdf) gives formulation-level curves only. Open data: **none found** for individual surfactants. Provenance: n/a. Incumbent: none. Seven: **none of the seven**. **Verdict: BACKLOG** (predict Γ_max/pC20 from SurfPro instead and simulate the kinetics). REPORTED.

**1.5 Interfacial tension against fuel (heptane / cyclohexane / gasoline), mN/m**
Why: the hard leg of S and the determinant of fuel pickup; the brief's numbers (AFFF–cyclohexane 0.52 vs 4.13 for F3 on heptane) and the **optimum-not-minimum** behaviour are consistent with the spec having dropped its numeric IFT limit. Type: **two-body** — needs the fuel as a feature. ML: **YES-WITH-CAVEATS** — only if the partner is encoded and only with far more data than exists. Open data: **the NRL database is the only compiled source I can find: 89 interfacial-tension measurements, mainly gasoline and heptane, across 132 materials of which 71 have SMILES** ([ACS Omega 10.1021/acsomega.5c01726](https://pmc.ncbi.nlm.nih.gov/articles/PMC12461422/), CC-BY-NC-ND 4.0 article, "not subject to U.S. Copyright"; the public XLSX is ~65% of NRL's 310 mixtures). **I searched specifically for per-surfactant (not per-formulation) IFT/spreading compilations and found none besides NRL** — the other candidates ([DTIC AD1191464](https://apps.dtic.mil/sti/trecms/pdf/AD1191464.pdf), which failed to fetch; [IAFSS](https://publications.iafss.org/publications/fss/8/719/view/fss_8-719.pdf); [Vt thesis](https://vtechworks.lib.vt.edu/items/72ce1ff9-bf39-481b-839d-933a80f106cd)) are formulation-level. **89 measurements is not an ML dataset.** Provenance: measured (single lab — low method heterogeneity, but also low generalisation). Incumbent: none. Seven: logKow **INDIRECT** (oil-phase affinity of the tail), dipole WEAK, rest NONE. **Verdict: DEAD as an ML target; PURSUE as a 20-row physics check.** REPORTED (XLSX unopened).

**1.6 Foam expansion ratio ≥5.0 and 25% drainage time ≥2.5 min (MIL-PRF-24385F "Foamability")**
Why: foam blanket mass and persistence — for F3 foams this, not film formation, is the actual suppression mechanism, so **the F3 route weights these far more heavily than the PFAS route**. Type: **process-level** (nozzle, pressure, air entrainment) + formulation. ML: **NO** — the measurement is a property of a nozzle and a solvent/polymer package, not of a molecule. Open data: NRL has 332 heptane + 108 gasoline foam-degradation-over-heated-fuel profiles, but tied to formulations. Provenance: measured. Incumbent: none. Seven: none of the seven. **Verdict: DEAD (unmodelable, but belongs on the map — it is the F3 route's primary lever).** VERIFIED (spec).

**1.7 Fire extinguishment time, 28 ft² pool, ≤30 s full strength / ≤45 s half / ≤55 s 5× seawater; 50 ft² ≤50 s**
Why: the actual purchase criterion; everything else is a surrogate. Both routes. Type: process-level. ML: **NO** — depends on pool size, fuel, flow rate, application density (spec caps 0.036 gal/ft²). Open data: NRL **211 pool-fire extinction profiles (136 heptane, 75 gasoline)** at varied flow rates — the best such set in existence and still formulation-level. Provenance: measured. Incumbent: none; no published structure→extinction model found. Seven: none of the seven. **Verdict: DEAD for ML; the NRL profiles are still the right validation target for a formulation-level screen.** REPORTED.

**1.8 Burnback resistance, ≥360 s (28 ft² full strength)** — why: re-ignition protection, the classic F3 weakness. Type: process-level. ML: **NO**. Data: NRL profiles, formulation-level. Seven: none. **DEAD.** VERIFIED (spec).

**1.9 Film formation and sealability — pass/fail "no sustained ignition"** — why: the vapour-suppression gate. **Pushback: the brief's point that fluorine-free foams with positive S still fail to seal, and that film formation plays no role in F3 suppression, means this endpoint has *no structural correlate at all* for the alternative route.** Type: formulation-level, binary. ML: **NO** (binary, few labels, formulation-defined). Data: none compiled. Seven: none. **DEAD.** VERIFIED (spec).

**1.10 Fuel pickup / oleophobicity of the foam blanket (fuel-in-foam, mg/L)** — why: the mechanistic replacement for "film formation" in F3 science; the SERDP/NRL oleophobic-surfactant programme exists for this. Type: two-body (surfactant × fuel) + formulation. ML: **NO** (no open labels). Data: **none found** in compiled form. Seven: logKow WEAK. **DEAD, flagged as the scientifically interesting gap.** REPORTED.

**1.11 Krafft temperature / low-temperature storage and freeze-thaw stability** — why: AFFF concentrate must survive −20 °C storage; anionic hydrocarbon replacements precipitate. Both routes, more binding for F3. Type: single-molecule (for a pure ionic surfactant). ML: **YES-WITH-CAVEATS** in principle. Open data: **none found** — I searched specifically for a Krafft-temperature dataset and there is no open compilation. Provenance: n/a. Incumbent: none open. Seven: none of the seven. **Verdict: BACKLOG — a genuine, unclaimed open-data gap someone could fill.** REPORTED.

**1.12 Seawater / hard-water tolerance (5× strength seawater performance)** — formulation-level; ML **NO**; data in NRL only as pass/fail formulation results; **none of the seven**. **DEAD.** VERIFIED (spec).

**1.13 Training-foam endpoints (expansion/drain only, no fire performance)** — process-level; ML **NO**; no data. **DEAD** but worth one line on the map: training foams are the easiest substitution win and need almost no prediction.

---

## 2. TEXTILES, LEATHER, CARPET, UPHOLSTERY, OUTDOOR GEAR

**2.1 Oil repellency grade, AATCC TM 118 (ordinal 1–8)**
Why: the attribute **fluorine-free chemistry cannot deliver at all** — the ZDHC/OIA DWR review states non-fluorinated chemistries do not provide oil repellency or stain release and that fluorinated chemistry is likely the only option for them ([ZDHC P05 DWR research](https://outdoorindustry.org/wp-content/uploads/2015/05/FINAL_ZDHC_P05_DWR-Research_Nov20121.pdf)). So this endpoint is **PFAS-route-only by definition**, and the PFAS-free route doesn't hit a different target here — it abandons the target. Type: **morphology-dependent** (fibre geometry, add-on %, cure) + formulation; the brief's settled finding that fluorinated segments segregate and saturate surface energy applies. ML: **NO** — ordinal 8-point scale, substrate-confounded, and no open data. Open data: **none found** (the ZDHC report gives only example thresholds: 4.0 as-delivered / 3.5 after wash on lightweight denim, 5.0/4.0 on tropical wool). Provenance: measured, scattered in trade literature. Incumbent: none published. Seven: **none of the seven**. **Verdict: DEAD.** REPORTED.

**2.2 Water repellency: AATCC TM 22 spray rating (0–100), ISO 9865 Bundesmann grade (1–5), AATCC TM 127 hydrostatic head**
Why: the attribute F3 alternatives *can* match — silicone and paraffin give good water repellency. **Both routes, and this is where the F3 target is genuinely different: the alternative must reach 80 spray rating / Bundesmann grade 4 while giving up oil repellency entirely.** Type: morphology-dependent. ML: **NO** (substrate-dominated; ordinal; no data). Open data: none found. Incumbent: none. Seven: none of the seven. **Verdict: DEAD.** REPORTED.

**2.3 Durability: repellency retained after 10–20 home launderings (AATCC 61/135) and after abrasion**
Why: **this, not oil repellency, is the actual binding constraint on F3 adoption** — silicone and paraffin durability to laundering is only moderate, paraffin's is poor. Both routes. Type: process-level (cure, crosslinker, laundering conditions). ML: **NO**. Data: none found. Seven: BDE **WEAK** (C–F vs C–H bond strength is a durability argument for the finish's chemical survival, but laundering failure is mechanical/removal, not bond scission — do not overclaim). **Verdict: DEAD for ML; flagged as the most commercially important unmodelable endpoint in my domain.** REPORTED.

**2.4 Critical surface tension (Zisman) of a smooth spin-coated film of the repellent polymer, mN/m**
Why: the only structure-sensitive surface-energy endpoint left once real-fabric roughness is excluded. Both routes. Type: single-molecule / morphology-dependent boundary case. ML: **YES-WITH-CAVEATS** — treating the brief's finding as settled: on rough/real surfaces the property saturates (coatings sit at 14–16 mN/m almost independently of the starting fluorinated oligomer's MW), so only the smooth-film version is learnable. Open data: **none found — no compilation exists** (re-confirmed, not re-litigated). Incumbent: group-contribution surface-tension estimators (parachor), formulation-level. Seven: dipole **INDIRECT** (polar component of surface energy), HOMO–LUMO WEAK (dispersive polarisability proxy), rest NONE. **Verdict: BACKLOG — the physics is sound and the data does not exist.** REPORTED.

**2.5 Fluorinated side-chain crystalline melting transition / surface-reorganisation temperature**
Why: the known failure mode of short-chain (C6) replacements — C8 side chains crystallise and hold the CF3 groups normal to the surface; C6 does not, which is *why* C6 underperforms. Mechanistically the most interesting single-molecule endpoint in textiles. Both routes (the C6 question is internal to the PFAS route). Type: single-molecule (repeat unit) + morphology. ML: **YES-WITH-CAVEATS**. Open data: **PolyOmics `tg` on 125,658 polymers incl. 3,821 PFAS resins, CC BY 4.0** — but that is Tg, MD-computed, not side-chain melting; no open dataset of side-chain Tm for fluoroacrylates. Provenance: computed (uniform, dataset-level tag). Incumbent: polymer-Tg ML is a mature field; nothing specific to fluoroacrylate side-chain order. Seven: **none of the seven** (this is a packing/thermal property; none of his seven speaks to crystallinity). **Verdict: PURSUE-IF — attractive mechanism, wrong-property data.** REPORTED.

**2.6 Hand / softness / air permeability / tear and abrasion retention after finishing** — formulation and process-level; ML **NO**; no data; none of the seven. **DEAD** (on the map because finish add-on trades directly against these).

**2.7 Side-chain hydrolysis to PFAA precursors** — **FLAG: sibling domain (environmental fate / biodegradation).** Mentioned only so the seam is visible: BDE and oxidation potential would be the relevant models, but the endpoint is not mine.

---

## 3. PAPER, BOARD AND FOOD-CONTACT MATERIALS

**3.1 Kit test rating, TAPPI T559 (1–12)**
Why: the grease-proofing acceptance test; the graded castor-oil/toluene/heptane series probes the coated surface's critical surface tension *and* its pinhole/porosity state. **Routes differ fundamentally: the PFAS route passes by low surface energy; the PFAS-free route (cellulose nanomaterials, ethyl cellulose, PVOH, moulded-fibre barrier coatings) passes by physical barrier/pore blocking** — so the F3 route's real targets are grease penetration time, Cobb-Unger and coating holdout, not kit rating, and a high kit rating on a barrier coating can be an artefact of film continuity. Type: **morphology-dependent** + formulation. ML: **NO** — ordinal, substrate- and coat-weight-dominated. Open data: **none found** as a compiled structure→rating dataset; recent PFAS-free papers report kit values per prototype only ([MDPI 3042-8092/2/4/27](https://www.mdpi.com/3042-8092/2/4/27), [PMC13688466](https://pmc.ncbi.nlm.nih.gov/articles/PMC13688466)). Incumbent: none. Seven: none of the seven. **Verdict: DEAD.** REPORTED.

**3.2 Grease/oil penetration time, hot-oil and turpentine tests, Cobb-Unger water absorption** — same analysis; formulation-level; ML **NO**; no compiled data; none of the seven. **DEAD**, but these are the endpoints the alternative route is actually scored on, so they belong on the map.

**3.3 Diffusion coefficient D_P of a migrant in the polymer/coating (cm²/s) — the regulatory half of migration**
Why: compliance with EU 10/2011 and FDA; a fluorinated additive's migration into food. Both routes. Type: **two-body** (migrant × polymer). ML: **YES-WITH-CAVEATS** — structurally the ideal ML target, and the incumbent is as weak as it gets. **I made the second serious attempt the brief asked for, and the gap is confirmed:**
- The regulatory incumbent is the Piringer AP* model. I pulled the per-polymer AP′* values from the [JRC practical guidelines (JRC59476)](https://publications.jrc.ec.europa.eu/repository/bitstream/JRC59476/reqno_jrc59476_mathmod_v10_cs_2010_09_24_final.pdf%5B1%5D.pdf): LDPE/LLDPE 11.5, HDPE 14.5, PP homo/random 13.1, PP rubber 11.5, PS −1, HIPS 1.0, SBS 10.5, PET >Tg 6.4, PET <Tg 3.1, PEN 5.0, PA6 0, PA6,6 2.0, PA12 2.6, rigid PVC −1.0, plasticised PVC = −1 + 0.52×(%plasticiser). **The migrant-specific input is molecular weight alone**; the document explicitly defers migrant-specific data to a Technical Guidance Document "in preparation" and contains no measured D_P table.
- Its underlying data is the **Mercea (2000) / Mercea & Piringer (1998) diffusion data bank** for LDPE/HDPE/PP, cited but **not public and not machine-readable**. No count of substances or references is given.
- [Welle's improved method](https://www.ivv.fraunhofer.de/content/dam/ivv/en/documents/Forschungsfelder/Produktsicherheit-und-analytik/Prediction_of_diffusion_coefficients.pdf) is PET-only, uses **molecular volume V (Å³) alone**, reports no R²/error (it models spread as ±20 % on V), and **releases no compiled data** — only fitted constants.
- [SFPPy](https://github.com/ovitrac/SFPPy) (ovitrac, **MIT licence**) is the best open software: it implements Piringer-type diffusivity and ships parsed FDA/EU Annex I/GB substance lists (2,566 substances), but **D and k are *calculated*, not measured** — it is not a data source.
- The one pp-LFER/QSPR paper (`10.1016/j.jhazmat.2020.122085`) remains paywalled; I did not open it and make no claim about its contents.
Open data: **none found.** Provenance of what exists: mixed and untagged at best; the JRC values are *regulatory upper bounds*, deliberately conservative, i.e. **not measurements and not fit targets**. Incumbent: **AP* with molecular weight only — the weakest incumbent in this entire chart.** Seven: logKow **WEAK** (free-volume/plasticisation argument only — diffusion is governed by penetrant volume and polymer free volume, not partitioning; do not claim more), rest NONE; PolyOmics `tg` + `density` + `sp_*` would be better features than any of his seven. **Verdict: PURSUE-IF — ideal target, weakest incumbent, and no labels. Someone has to generate or buy the data; he cannot get there from open sources.** VERIFIED (JRC, Welle, SFPPy opened).

**3.4 Partition coefficient K(P,F) between polymer and food/simulant**
Why: the other half of migration. Both routes. Type: **two-body**. ML: **YES-WITH-CAVEATS**. Open data: **none found**; the JRC guidance uses crude defaults — K(P,F)=1 for highly soluble worst case and **1000 for sparingly soluble lipophilic substances in aqueous food** — which is a placeholder, not data. Provenance: regulatory default, not measured. Incumbent: those two constants. Seven: **logKow DIRECT-adjacent** — K(P,F) is a partition coefficient between a condensed organic phase and food/simulant, and his logKow model is the closest first-principles analogue in his set; **logKaw INDIRECT** for volatile migrants and set-off. This is the single best fit for his partition models in my whole domain. **Verdict: PURSUE-IF — real mechanistic fit, zero labels.** VERIFIED (JRC).

**3.5 Specific migration limit compliance (mg/kg food) and overall migration (10 mg/dm²)** — **FLAG: regulatory sibling.** Process/regulatory; ML **NO** as a molecular property.

**3.6 WVTR / OTR of coated moulded fibre and barrier board** — morphology-dependent; ML **NO**; PolyOmics has no permeability; no open fluorinated-coating permeability set. **DEAD.**

**3.7 Repulpability / recyclability of the coated board** — process-level; ML **NO**; no data; none of the seven. **DEAD** — but it is a top-three purchase criterion for the PFAS-free route, so it stays on the map.

**3.8 Vapour pressure / boiling point of the fluorinated additive (set-off, oven and microwave use)** — single-molecule, **YES** (large open vapour-pressure data exists, e.g. EPA/OPERA-type sets), but **none of the seven** covers it. Noted as a target where he would need an eighth model.

---

## 4. PAINTS, COATINGS, INKS, SEALANTS, ADHESIVES, PRIMERS

**4.1 Dynamic surface tension of the wet coating (max bubble pressure, mN/m at 10–1000 ms) → crater/craw/levelling control**
Why: the actual job of a coatings fluorosurfactant — ~1,000 ppm of a fluorosurfactant drops γ to ~20 mN/m and prevents cratering on contaminated substrates. **Both routes, different targets: the F-free route (siloxanes, Gemini hydrocarbons) often cannot reach the same γ, so formulators compensate with defoamer/rheology changes and accept a higher γ with better recoatability.** Type: formulation-level, but surfactant-dominated. ML: **YES-WITH-CAVEATS** — equilibrium analogues (γ_CMC, pC20) are learnable from SurfPro; the dynamic value is not (no data). Open data: SurfPro for the equilibrium surrogates (18/6 fluorinated respectively — thin). Provenance: measured with per-value DOI. Incumbent: SurfPro models. Seven: dipole INDIRECT, logKow INDIRECT, rest NONE. **Verdict: PURSUE-IF.** VERIFIED.

**4.2 Hansen solubility parameters δD, δP, δH (MPa^0.5)**
Why: compatibility of a fluorinated additive/binder with solvent and resin — decides whether the additive disperses, blooms or surface-segregates; also drives ink wetting and adhesive tack. Both routes. Type: single-molecule. ML: **YES** — the cleanest YES in this application. Open data: **[HSP-predictions](https://github.com/darjacvetkovic/HSP-predictions), MIT licence, 1,192 rows / 1,161 unique SMILES, 67 fluorinated at ≥1 F, 38 at ≥3 F — VERIFIED by opening the file**; plus **PolyOmics `sp_total/sp_vdw/sp_ele` on 125,658 polymers incl. 3,821 PFAS resins, CC BY 4.0** (REPORTED). Provenance: HSP = derived-from-measurements (solubility-sphere fits), **no per-row provenance — flagged**; PolyOmics = computed, uniformly. Incumbent: Y-MB/HSPiP group contribution; the repo's own XGBoost (mordred+RDKit descriptors) and per-component GNNs — no accuracy given on the repo page, see `10.1016/j.chemolab.2024.105168`. Seven: **dipole moment DIRECT for δP — δP is dipole²/molar volume by construction, which is as definitional as it gets in this chart**; HOMO–LUMO WEAK for δD (polarisability); logKow INDIRECT for δH balance; rest NONE. **Verdict: PURSUE — best structural fit, permissive licence, verified file.** VERIFIED.

**4.3 Glass transition temperature and minimum film-forming temperature of the binder (°C)**
Why: block resistance vs coalescence; fluorinated comonomers raise Tg and change MFFT. Both routes. Type: single-molecule (repeat unit) + formulation (coalescent). ML: **YES**. Open data: **PolyOmics `tg`, `tg_rmse`, `tg_cooling_rate` on 125,658 polymers incl. PFAS.csv (3,821), CC BY 4.0**; experimental PoLyInfo is **not redistributable** (explicitly stated). Provenance: **computed, uniformly tagged — no silent mixing. This is the cleanest provenance situation in my domain.** Incumbent: polymer-Tg ML is mature and strong (sim2real transfer work exists on exactly this database). Seven: **none of the seven** — honest answer; Tg is a chain-packing property. PolyOmics' own `qm_homo/qm_lumo/qm_dipole/vdw_volume` columns are better features and **already computed**. **Verdict: PURSUE as a data source, not as a model his seven feed.** REPORTED.

**4.4 Refractive index, Abbe number, haze (clear coats, glazing films, optical inks)**
Why: low-RI fluoropolymer topcoats and AR films; clarity of architectural glazing. Both routes. Type: single-molecule + morphology (crystallinity → haze). ML: **YES** for RI. Open data: PolyOmics `refractive_index`, `refractive_index_sos`, `abbe_number_sos`. Provenance: computed. Incumbent: strong (RI is among the best-predicted polymer properties). Seven: HOMO–LUMO gap **INDIRECT** (Moss-type bandgap–RI relation, and a real argument for fluoropolymers' low RI), dipole WEAK, rest NONE. **Verdict: PURSUE-IF — a legitimate place where his HOMO–LUMO model has a defensible mechanistic claim.** REPORTED.

**4.5 Dielectric constant / loss tangent** — **FLAG: sibling domain (industrial/technical, electronics).** PolyOmics has `static_dielectric_const` and `efdp_dielectric_loss_tan` if the sibling wants it.

**4.6 Static/advancing/receding water and oil contact angle on the cured film** — **settled per brief: structure-insensitive on real films (14–16 mN/m almost independent of the fluorinated oligomer's MW).** Type: morphology-dependent. ML: **NO**. Data: none compiled. Seven: none of the seven. **DEAD — and I agree with the brief that this should not be revisited.**

**4.7 Adhesion (ASTM D3359 cross-hatch), pencil hardness, impact, flexibility** — formulation/morphology; ML **NO**; no data; none of the seven. **DEAD.**

**4.8 Weathering: QUV/Florida gloss retention, Δb*, chalking (AAMA 2605: 10-yr Florida, 50 % gloss retention)** — why: the headline claim of PVDF architectural coatings. Type: process-level + morphology. ML: **NO** as an endpoint. Seven: **BDE INDIRECT** and **oxidation potential INDIRECT** — see 7.6, where I treat this properly. **DEAD as stated; alive in its reframed form.**

**4.9 Anti-graffiti / easy-clean / soil release** — morphology-dependent; ML **NO**; no data. **DEAD.**

**4.10 Surface-segregation driving force (difference in surface energy between fluorinated additive and matrix)**
Why: it is *why* 0.1 % of a fluorinated additive controls the whole surface. Type: two-body (additive × matrix) + morphology. ML: **YES-WITH-CAVEATS** if both partners are featurised; **no labels exist.** Data: none found. Seven: dipole INDIRECT, logKow INDIRECT (as a surrogate for incompatibility), rest NONE; HSP distance Ra from 4.2 is the better feature. **Verdict: BACKLOG.**

---

## 5. COSMETICS AND PERSONAL CARE

**5.1 Transfer/sebum resistance of long-wear colour cosmetics; 5.2 coefficient of friction / slip of a powder film; 5.3 spreadability and film formation**
Why: PTFE, perfluorononylethyl stearate and polyperfluoromethylisopropyl ether serve as **"hair and skin conditioning agents, emulsifiers, stabilisers, oil and water-resistant agents, lubricants, bulking agents and/or oil-resistant surfactants"** ([OECD, 10.1787/baa236f5-en](https://www.oecd.org/en/publications/per-and-polyfluoroalkyl-substances-and-alternatives-in-cosmetics-report-on-commercial-availability-and-current-uses_baa236f5-en.html)). OECD judges feasible alternatives widely available, but notes **drop-in replacement is unlikely — whole-product reformulation is usually needed**, which is exactly what makes these endpoints formulation-level. Type: **formulation-level and morphology-dependent** (particle shape, packing, oil phase). ML: **NO** — and not because of missing data alone: "slip" and "transfer resistance" have no agreed instrumented endpoint, and no standard test method is named even in the OECD review. Open data: **none found — for any cosmetic performance endpoint involving PFAS. This is a complete void and that is the finding.** Provenance: n/a. Incumbent: none. Seven: **none of the seven**. **Verdict: DEAD.** REPORTED.

**5.4 Dermal permeability coefficient K_p / skin penetration of the fluorinated ingredient** — Type: single-molecule. ML: **YES-WITH-CAVEATS** (Potts–Guy-type models exist, logKow + MW). Seven: **logKow DIRECT** (it is literally a term in Potts–Guy). But **FLAG: this is exposure/toxicology, i.e. a sibling's domain, not consumer performance** — I include it only so the seam is visible, and the CIR safety assessment of polyfluorinated polymers ([PMID 37978581](https://pubmed.ncbi.nlm.nih.gov/37978581/)) sits on the same seam. **Verdict: not mine.**

---

## 6. SKI WAX AND SPORTS EQUIPMENT

**6.1 Ski–snow coefficient of friction (dynamic COF) / glide time**
Why: the only reason fluorinated waxes existed; the FIS ban removed the market. Type: **process-level and morphology-dependent** — snow crystal type, temperature, humidity, load, base structure, wax application thickness all dominate. ML: **NO**. Open data: **none found.** The most recent open-access tribometer study ([Sports Eng. 10.1007/s12283-025-00488-6](https://link.springer.com/article/10.1007/s12283-025-00488-6)) measures COF across wax *thickness* levels, not wax chemistry, does not discuss fluorine content at all, simulates rather than measures time loss (~10 s and ~17 s per 10 km for thin/thick grip wax), and states data are **"available upon reasonable request"** — not open. Provenance: measured, single study. Incumbent: none. Seven: **none of the seven**. **Verdict: DEAD — and push back on spending any effort here: the regulated market has gone, the physics is dominated by snow not molecule, and there is no data.** REPORTED.

**6.2 Wax drop point / melting range and hardness** — single-molecule-ish; ML **YES-WITH-CAVEATS** (small-molecule Tm prediction is a solved-ish, mediocre field); open data exists for Tm generally but **nothing fluorinated-wax-specific**; **none of the seven**. **Verdict: DEAD (low value).**

**6.3 Water/ice contact angle and ice adhesion strength (kPa)** — morphology-dependent; ML **NO**; no compilation; none of the seven. **DEAD.**

**6.4 FIS fluoro-ban compliance testing (XRF screening thresholds)** — **FLAG: regulatory sibling.**

---

## 7. CONSTRUCTION AND ARCHITECTURAL MEMBRANES, ROOFING, GLAZING FILMS

**7.6 (lead entry) Photo- and thermo-oxidative durability of the fluoropolymer itself, expressed as C–F / backbone bond dissociation energy**
Why: PVDF/ETFE/FEVE architectural coatings and ETFE cushions are sold on 30-year weatherability, and the mechanistic basis of that claim is the strength of the C–F bond and the absence of UV-absorbing chromophores in the backbone. **PFAS route only — there is no fluorine-free chemistry that claims the same lifetime, so the alternative route's target shifts to maintenance interval and recoatability, a different quantity entirely.** Type: single-molecule (repeat unit) for the intrinsic term; morphology/process for the realised lifetime. ML: **YES-WITH-CAVEATS** — the bond-energy proxy is predictable (that is his best model); the *lifetime* is not. Open data: none found for fluoropolymer weathering lifetimes; PolyOmics has no degradation property. Provenance: n/a. Incumbent: none quantitative. Seven: **BDE DIRECT** (definitional for the proxy), **oxidation potential INDIRECT** (susceptibility to oxidative initiation), **HOMO–LUMO gap INDIRECT** (absorption onset → photo-initiation), dipole/logKow/logKaw/reduction NONE. **Verdict: PURSUE-IF — the strongest mechanistic claim his flagship BDE model has anywhere in my domain, but with no labelled endpoint to validate against, so it can only be sold as a *descriptor*, not a prediction.** REPORTED.

**7.1 Solar/visible transmittance, haze and g-value of ETFE/PVDF film** — morphology/formulation; ML **NO** for transmittance; PolyOmics `refractive_index` is the learnable adjacent property; none of the seven directly (HOMO–LUMO WEAK via absorption onset). **DEAD as stated.**

**7.2 Weathering lifetime, gloss retention, chalking (AAMA 2605)** — process-level; ML **NO**; see 7.6 for the modelable reframing. **DEAD.**

**7.3 Tensile strength, tear, creep of PTFE-coated glass fabric** — morphology-dependent (fabric + coating); ML **NO**; no data. **DEAD.**

**7.4 Reaction-to-fire class (EN 13501, ASTM E84) and thermal decomposition onset** — formulation-level for the class, single-molecule for Td. ML: **NO** for the class; see 8.3 for Td. Seven: BDE INDIRECT (via Td). **DEAD as stated.**

**7.5 Surface soiling / self-cleaning / dirt pickup resistance** — morphology-dependent; ML **NO**; no data; none of the seven. **DEAD.**

---

## 8. COOKWARE, NON-STICK, BAKEWARE RELEASE

**8.3 Thermal decomposition onset temperature / continuous-use temperature of the coating polymer (°C)**
Why: the safety and durability boundary (PTFE pyrolysis, PFIB/HF release) and the headline spec of sol-gel competitors; PPG quotes continuous use at 550 °F (288 °C) for its sol-gel and relies on thermal-cycling claims for PTFE ([PPG non-stick](https://www.ppg.com/en-US/industrialcoatings/industrial-blog/non-stick-coatings-performance)). **Both routes, different targets: PTFE's limit is chemical decomposition; sol-gel's limit is loss of the unbonded release oil, tested by thermal shock (600 °F/316 °C for 1 h then cold-water plunge) and dishwasher cycling, not by decomposition.** Type: single-molecule (repeat unit), modulated by filler/primer. ML: **YES-WITH-CAVEATS**. Open data: **none found** — no open compilation of fluoropolymer Td; PolyOmics has `tg` and `thermal_conductivity` but no decomposition temperature. Provenance: n/a. Incumbent: group-contribution Td estimators, weak. Seven: **BDE DIRECT** (weakest-bond scission is the initiating step of thermal decomposition — the most defensible first-principles link his best model has in this domain), oxidation potential WEAK, rest NONE. **Verdict: PURSUE-IF — strong mechanism, zero open labels. If he can find or generate a few hundred Td values for fluoropolymer repeat units, this is his best consumer-materials story.** REPORTED.

**8.1 Release performance — dry-egg rating (5→1), burnt-milk and pancake release after abrasion**
Why: the consumer-visible function. Both routes. Type: **morphology-dependent and formulation-level**; note that these are **proprietary house methods, not standards — PPG states ASTM standards do not cover non-stick coatings and the Cookware & Bakeware Alliance standards are not uniformly used.** ML: **NO** — ordinal, house-method, no inter-lab comparability, no open data. Open data: **none found.** Seven: none of the seven. **Verdict: DEAD — and worth telling him that the absence of a standard, not the absence of data, is the blocker.** REPORTED.

**8.2 Abrasion/scratch durability — LGA shaker test, PPG "happy flower" mechanical scratch (300 g ball-point load, 2 h in hot oil at 300 °F, rated 0–9), Taber** — morphology-dependent; ML **NO**; no open data; none of the seven. **DEAD.** REPORTED.

**8.4 Coefficient of friction of the cured coating** — morphology-dependent; ML **NO**; no open fluoropolymer CoF compilation found; none of the seven. **DEAD.**

**8.5 Work of adhesion between food soil and the coating (mJ/m²) — the physically correct version of "release"** — Type: **two-body** (soil × surface). ML: **NO** (no labels at all). Seven: dipole WEAK (polar component of surface energy); rest NONE. **DEAD, but it is the right endpoint if anyone ever funds the measurement.**

**8.6 Fluoropolymer processing aids / PTFE emissions during cure** — **FLAG: siblings (industrial sector + environmental fate).**

---

## 9. CLEANING PRODUCTS, FLOOR POLISHES, WAXES

**9.1 pC20 (efficiency: −log of the concentration that lowers γ by 20 mN/m) and Γ_max / A_min**
Why: surfactant efficiency and packing — the economics of a cleaner, and the inputs to any dynamic-adsorption model. Both routes. Type: single-molecule. ML: **YES**. Open data: SurfPro — **pC20 on 636 compounds but only 6 fluorinated; Γ_max/A_min on 700/679 with 18 fluorinated** (VERIFIED). CC BY-NC-SA 4.0. Provenance: measured, per-value DOI. Incumbent: SurfPro pC20 MAE ≈0.26/RMSE ≈0.36; Brozos MTL+ensemble Γ RMSE 0.56 — and **the Brozos paper states its Γ dataset includes fluorinated components without saying how many**, so there is no clean fluorinated benchmark anywhere. Seven: logKow INDIRECT, dipole WEAK, rest NONE. **Verdict: PURSUE-IF — the 6-compound fluorinated tail on pC20 makes a fluorinated fine-tuning claim indefensible today.** VERIFIED.

**9.2 CMC and γ_CMC for cleaning formulations** — as 1.2/1.3. **BACKLOG** (incumbents good).

**9.3 Wetting time on low-energy soil (Draves, ASTM D2281) and levelling** — formulation-level; ML **NO**; no open data; none of the seven. **DEAD.**

**9.4 Detergency / soil removal (Terg-O-Tometer, ΔR)** — formulation-level, soil- and fabric-specific; ML **NO**; no open data; none of the seven. **DEAD.**

**9.5 Floor polish gloss (60° specular), levelling, black heel mark and scuff resistance, recoatability** — formulation/morphology; ML **NO**; no data; none of the seven. **DEAD.** (Fluorosurfactant here is a levelling aid at ppm — see 4.1 for the modelable surrogate.)

**9.6 Krafft point for cold-water cleaning** — see 1.11; **none found**, genuine gap.

**9.7 Foam height / foam stability (Ross-Miles, ASTM D1173)** — formulation and process-level; ML **NO**; **I searched for an open foamability/foam-height dataset and found none** — the surfactant ML literature covers CMC, γ_CMC, Γ and pC20 and stops there. **DEAD, and the absence is itself a finding: foam, the thing everyone wants, is the thing nobody has data for.**

---

## Three most promising

1. **Hansen δP from the dipole-moment model (4.2).** The only *definitional* link between one of his seven and a target in my domain: δP = dipole²/molar volume by construction. The dataset is open under **MIT** (not NC), I verified it by opening it (1,161 unique SMILES, 67 fluorinated at ≥1 F), and the incumbent is group contribution. It serves paints, inks, adhesives, textile finish compatibility and additive-blooming at once. Caveat to state loudly: HSP values are fitted from solubility spheres, not measured, and there is **no per-row provenance**.
2. **PolyOmics as the base dataset for the whole coatings/membranes/film block (4.3, 4.4, 2.5).** CC BY 4.0, 125,658 polymers with Tg, density, solubility parameters, refractive index and dielectric data, **plus a 3,821-structure PFAS.csv**, and it already carries `qm_homo`, `qm_lumo`, `qm_dipole`, `vdw_volume` per record. That is literally the architecture he described — a large mostly-non-fluorinated base plus a fluorinated subset, with his own feature types pre-computed. Provenance is uniform and tagged (computed), with experimental PoLyInfo explicitly non-redistributable. **This is the highest-leverage item I found and it was not in the brief.**
3. **BDE as a durability descriptor for fluoropolymer thermal decomposition and architectural weathering (8.3, 7.6).** His best model, a first-principles link (weakest-bond scission initiates decomposition), and the two applications where the PFAS route's premium is justified on exactly that basis. Conditional on him finding or generating Td labels — none are open.

## Three clearest dead ends

1. **Everything scored by a contact angle, a spray rating, an oil-repellency grade or a kit rating (2.1, 2.2, 4.6, 3.1).** Two independent reasons, either sufficient: the property saturates with structure once fluorinated segments segregate to the interface, and the labels are ordinal, substrate-confounded and uncompiled. This is the commercial heart of textiles and food-contact paper, and it is closed to single-molecule ML — his or anyone's.
2. **Food-contact diffusion coefficients (3.3).** I made the second serious attempt. The incumbent really is molecular weight alone (Piringer AP*, per-polymer constants from JRC59476); Welle's improvement is PET-only on molecular volume alone with no released data; the underlying Mercea (2000) data bank is cited but not public; SFPPy is MIT-licensed software that *calculates* D and k rather than storing measurements; the one QSPR paper is paywalled. **Conclusion: there is no machine-readable compilation of polymer diffusion coefficients in the open. The gap is confirmed, not merely unfound.**
3. **Cosmetics performance (5.1–5.3) and ski-wax glide (6.1).** Zero open data, no agreed instrumented endpoint in cosmetics, and in ski wax the physics is dominated by snow state rather than molecule and the regulated market has disappeared. Both have high regulatory salience and near-zero technical tractability — exactly the kind of entry that looks important and is not.

## Flagged for the auditor

**Blocked / unverified**
- **NRL SI XLSX (`ao5c01726_si_002.xlsx`, 471 KB) could not be downloaded** — proxy 403 on `pmc.ncbi.nlm.nih.gov`, `pubs.acs.org`, `ncbi.nlm.nih.gov`. **The fluorinated-subset count remains UNVERIFIED.** The paper gives no fluorinated or hydrocarbon counts in text (only 39 of 71 SMILES silicone-containing, 50 of 61 undefined-structure materials silicone), names fluorinated examples (Cap, PFOA) without quantifying them, and the public file holds 195 compositions of NRL's 310 (≈65 %). Also note two internal inconsistencies in the paper: **71 vs 72 SMILES-linked materials**, and **201 vs 278 effective-diffusion-coefficient values**. Needs `pmc.ncbi.nlm.nih.gov` and `huggingface.co` allowlisted.
- **PolyOmics `PFAS.csv` could not be downloaded** (`huggingface.co` 403). Counts are card-level REPORTED, and the card's **3,821 PFAS structures conflicts with the paper's Fig. 3e figure of 1,616 PFAS compounds**; the card's own row counts also disagree with the HF viewer (358,002 card total vs 176k `all_data` / 95.3k `general_polymers` in the viewer). Resolve before quoting.

**Corrections and refinements to the brief**
- SurfPro: brief's "189 distinct references" = the `Ref_*` columns only. `SubRef_*` adds 193, union 271. The **paper** claims 1,624 entries from 223 sources; the released CSV has 1,503. Distinguish these three numbers.
- SurfPro fluorinated coverage is much thinner per endpoint than "51" implies: **Π_CMC and pC20 have only 6 fluorinated compounds; γ_CMC/Γ_max/A_min only 18; and all fluorinated rows come from just 17 distinct references.** Any fluorinated fine-tuning claim built on SurfPro should be stated at these numbers.
- HSP: I count **67** fluorinated at ≥1 F, not 63 (38 at ≥3 F matches). Columns are `δD/δP/δH` plus an unnamed index and a name column `al`, and CAS values are stored as Python bytes literals (`b'630-20-6'`) — a parsing trap.
- **MIL-F-24385F carries no numeric limit on surface tension or interfacial tension in the current revision** (18 dyn/cm was the 1969 original, 20 in the 1967 "B"; the 5 dyn/cm IFT figure is also from 1969). Only S ≥ 3 dyn/cm, expansion ≥ 5.0 (reduced from 6:1 in revision F) and 25 % drainage ≥ 2.5 min survive, with extinguishment ≤30/45/55 s and burnback ≥360/300/200 s. The spec's own history is evidence for the brief's "IFT has an optimum, not a minimum".

**Premise challenges**
- **Building a spreading-coefficient predictor serves the PFAS route he says he wants to replace.** S is necessary-but-not-sufficient, film formation plays no role in fluorine-free suppression, and the spec gates on it only for AFFF. For the alternative route the real targets are expansion ratio, drainage, burnback and fuel pickup — all formulation- and process-level, i.e. unmodelable. The honest conclusion is that **his tools cannot touch the decisive endpoints of the single most policy-urgent application in my domain**, and the chart should say so rather than offering S as a consolation.
- **The target everyone assumes is important and is not: oil repellency grade in textiles.** Fluorine-free chemistry does not deliver it and is not marketed for it; the actual blocker on F3 adoption is water repellency *retained after laundering and abrasion*. Effort aimed at "predicting repellency" is aimed at the wrong half.
- **The reduction-potential model has no application anywhere in my nine sectors.** I found no endpoint for which I could construct even a WEAK argument. Oxidation potential barely survives (7.6, 8.3). He should expect this domain to exercise BDE, dipole, HOMO–LUMO and logKow, and nothing else.
- Several of his strongest-fitting targets here (3.3, 3.4, 8.3, 7.6) have **sound mechanism and zero open labels**. That pattern — not weak mechanism — is the binding constraint in consumer/surface applications, which is the opposite of the environmental-fate domain. Worth reconciling with the sibling agents.

**Seams with sibling domains** — environmental fate/biodegradation: AFFF degradation and PFAA precursors from textile side chains (2.7), PTFE pyrolysis emissions (8.6). Regulatory/rating: SML and overall-migration compliance (3.5), FIS fluoro-ban XRF screening (6.4), cosmetics restrictions and the CIR polyfluorinated-polymer assessment (5.4), Maine/Vermont/Oregon cookware testimony and "PFAS-free" claim substantiation. Industrial/technical: dielectric constant and loss tangent for electronics coatings (4.5), fluoropolymer processing aids (8.6). Cross-claim risk: both the fate agent and I may cite SurfPro and PolyOmics — I have given file-verified counts so the auditor can check for double-counting.

**Memory:** nothing in the user's memory store was material to this task beyond identity; the BDE-model and platform notes are consistent with the brief and I did not rely on them for any factual claim here.

**Sources** — [SurfPro paper](https://pubs.rsc.org/en/content/articlehtml/2025/dd/d4dd00393d) · [SurfPro Zenodo](https://zenodo.org/records/14931937) · [HSP-predictions](https://github.com/darjacvetkovic/HSP-predictions) · [PolyOmics on Hugging Face](https://huggingface.co/datasets/yhayashi1986/PolyOmics) · [PolyOmics paper](https://arxiv.org/pdf/2511.11626) · [RadonPy](https://github.com/RadonPy/RadonPy) · [NRL surfactant database](https://pmc.ncbi.nlm.nih.gov/articles/PMC12461422/) · [MIL-F-24385F](https://cdn.toxicdocs.org/85/85EMQ6eoR34RkE5e7agRb0wMy/85EMQ6eoR34RkE5e7agRb0wMy.pdf) · [JRC migration-modelling guidelines](https://publications.jrc.ec.europa.eu/repository/bitstream/JRC59476/reqno_jrc59476_mathmod_v10_cs_2010_09_24_final.pdf%5B1%5D.pdf) · [Welle PET diffusion method](https://www.ivv.fraunhofer.de/content/dam/ivv/en/documents/Forschungsfelder/Produktsicherheit-und-analytik/Prediction_of_diffusion_coefficients.pdf) · [SFPPy](https://github.com/ovitrac/SFPPy) · [container–content interactions review](https://arxiv.org/pdf/2502.09070) · [Brozos surfactant GNN](https://ar5iv.labs.arxiv.org/html/2401.01874) · [temperature-dependent CMC GNN](https://ar5iv.labs.arxiv.org/html/2403.03767) · [ZDHC DWR research](https://outdoorindustry.org/wp-content/uploads/2015/05/FINAL_ZDHC_P05_DWR-Research_Nov20121.pdf) · [PPG non-stick testing](https://www.ppg.com/en-US/industrialcoatings/industrial-blog/non-stick-coatings-performance) · [OECD PFAS in cosmetics](https://www.oecd.org/en/publications/per-and-polyfluoroalkyl-substances-and-alternatives-in-cosmetics-report-on-commercial-availability-and-current-uses_baa236f5-en.html) · [ski tribometer study](https://link.springer.com/article/10.1007/s12283-025-00488-6) · [AFFF dynamic surface/interfacial tension](https://publications.iafss.org/publications/fss/8/719/view/fss_8-719.pdf) · [cellulose-nanomaterial grease-resistant films](https://www.mdpi.com/3042-8092/2/4/27) · [ethyl-cellulose coated moulded kraft](https://pmc.ncbi.nlm.nih.gov/articles/PMC13688466) · [CIR polyfluorinated polymers assessment](https://pubmed.ncbi.nlm.nih.gov/37978581/)

Local verified files: `/home/claude/dl/surfpro/surfpro_literature.csv`, `/home/claude/dl/hsp/HSP_SMILES.csv`; analysis scripts `/home/claude/work/an.py`, `/home/claude/work/an2.py`.