# Endpoint catalogue — Regulatory criteria, hazard frameworks, environmental ratings, water-treatment removability (Agent: regulatory/treatment domain)

Format per entry: **1 Framework | 2 Target+threshold | 3 Why/route | 4 Property type | 5 ML buildable? | 6 Open data | 7 Label provenance | 8 Incumbent | 9 Which of his 7 models | VERDICT | CONFIDENCE**

Confidence key: VERIFIED = I opened the file/page and read the number; REPORTED = stated in a primary or authoritative secondary source I read but not the underlying file; UNCERTAIN = inferred or single weak source.

**Blocked-domain note:** `pasteur.epa.gov` (EPA ScienceHub file host) is refused by this session's egress proxy (HTTP 403). The single most important dataset I found lives there, so it is REPORTED, not VERIFIED. `nature.com`, `pubs.rsc.org`, `echa.europa.eu` document endpoints and `pmc.ncbi.nlm.nih.gov` also failed or served CAPTCHA. Where that happened I say so.

---

## A. HAZARD AND PERSISTENCE FRAMEWORKS

### A1. REACH Annex XIII / CLP — Persistence (P and vP)
2. Degradation half-life. P: DT50 > 60 d marine water, > 40 d fresh/estuarine water, > 180 d marine sediment, > 120 d fresh sediment, > 120 d soil. vP: > 60 d any water, > 180 d any sediment, > 180 d soil. (VERIFIED from HSA/ECHA training deck, https://www.hsa.ie/media/o2nbi1bw/4-new-clp-hazard-classes-for-pbtvpvb-and-pmtvpvm-properties.pdf)
3. Both routes, and it is the *gateway* criterion — P/vP is shared by PBT, vPvB, PMT and vPvM, so one persistence call drives four hazard classes. For PFAS it is pro-forma (perfluoroalkyl moiety is treated as non-degradable); for *alternatives* it is the live question and the thing that actually decides a substitution. A partially fluorinated alternative that is vP still fails, which is why "short-chain" and "fluorine-free but still persistent" substitutes keep getting rejected.
4. Composite-or-categorical (a threshold rule on a simulation-test endpoint).
5. YES for the component (DT50 as a continuous target) — but this is the **sibling environmental-fate agent's** endpoint; NO for the criterion as a yes/no, because for PFAS the label is assigned by convention, not measured. **Modelling P for PFAS is a degenerate problem: nearly all positives.**
6. ECHA REACH study results (IUCLID bulk extract, https://iuclid6.echa.europa.eu/reach-study-results). Scope established by Rüdel/Kowalczyk-style analysis of PFAS under REACH (ScienceDirect S0048969723012342, VERIFIED abstract+body via fetch): 531 PFAS registered as of Sept 2021, 515 analysed (169 full registrations, 118 NONS, 228 intermediates). Ready-biodegradability: 286 initial study records reduced to 186 after quality screening, covering **114 substances**; two "passes" were artefacts, so **zero PFAS readily biodegradable**. Simulation tests survived screening at only 20 % (soil), 9.8 % (water), 29 % (hydrolysis). Licence: ECHA dissemination terms; **automated bulk scraping of the ECHA website is prohibited** — the authors had to use the IUCLID "REACH study results" download, which omits classification, tonnage, registrant and all free-text fields.
7. **Mixed-and-untagged, and heavily regulatory-assigned.** Registration dossiers mix measured, read-across and QSAR without a reliable machine-readable flag; the paper notes QSAR entries showed *fewer* quality flags only because applicability-domain info sat in free text that the bulk extract strips. Deliberately conservative: vP is assigned to PFAS on structural grounds.
8. BIOWIN (EPI Suite) / OPERA biodegradation half-life; both use fragment counts and 2-D descriptors, and both are known to fail on perfluorination.
9. **NONE of the seven directly.** BDE is mechanistically relevant to C–F cleavage but abiotic; INDIRECT at best.
**VERDICT: BACKLOG (and defer to the fate agent) — label is a convention for PFAS, so the model would learn the convention.** CONFIDENCE: VERIFIED.

### A2. REACH Annex XIII — Bioaccumulation (B / vB)
2. BCF > 2000 (B); BCF > 5000 (vB). VERIFIED, same source.
3. Both routes. Note the known failure mode: PFAS B assessment via fish BCF *under-calls* long-chain PFSAs because accumulation is protein-binding-driven, not lipid-driven, so regulators increasingly use serum half-life instead. An alternative is judged on the same BCF rule, which is a seam where the criterion is arguably wrong for the chemistry.
4. Single-molecule (BCF) wrapped in a threshold.
5. YES-WITH-CAVEATS. ECOTOX has 872 fluorinated compounds with a BCF floor of 0.390 (per your prior verification) — usable but the floor means few distinct references.
6. ECOTOX (already verified upstream); REACH dossiers: 129 initial BCF/BAF/BMF study records → 60 after screening, 19 solvent-mediated, five substances with BCF > 2000 of which four had quality issues, one was (Q)SAR. VERIFIED from the ScienceDirect body.
7. Mixed; the REACH subset is explicitly **mixed experimental + (Q)SAR with per-record study-type tagging only in a hand-built table**.
8. BCFBAF (EPI Suite, logKow-driven), OPERA BCF.
9. **logKow — INDIRECT.** logKow is the incumbent descriptor and the reason the incumbent fails for PFAS. Supplying a better logKow does not fix a wrong mechanism. WEAK as a value-add.
**VERDICT: BACKLOG — the incumbent's error is mechanistic, not descriptor-quality.** CONFIDENCE: VERIFIED.

### A3. CLP PMT / vPvM — Mobility criterion
2. **M: log Koc < 3. vM: log Koc < 2. For ionisable substances the criterion is met if the *lowest* log Koc in the pH 4–9 range is below the cut-off.** VERIFIED (HSA/ECHA deck).
3. **This is the criterion PFAS specifically triggered, and it is the single most PFAS-shaped regulatory endpoint in existence.** Both routes, but it is *worse* for alternatives: the standard move away from long-chain PFAS is to shorter, more water-soluble analogues, which lowers Koc and walks straight into vM. PMT/vPvM is therefore the criterion that closes the "short-chain is safer" escape route, and commercially it is what is making formulators abandon fluorination altogether rather than shorten the chain. TFA (CF3COOH) is the limit case: tiny, ultra-mobile, essentially unremovable.
4. Composite-or-categorical (threshold on Koc + P + T), with **Koc as a clean single-molecule continuous component**.
5. **YES for Koc — this is the best regulatory-side ML target in my domain.** The criterion itself is a decision rule (NO), but the only quantitative component that is not already covered by P or T is Koc, and Koc is exactly the kind of partition coefficient his pipeline already does.
6. Weak. OPERA Koc has **48 fluorinated compounds from only 7 references** (your prior finding) — that is the ceiling of open experimental Koc for fluorinated chemicals and it is too small. The REACH PFAS analysis found **no usable count of experimental log Koc at all** and fell back on **COSMOtherm-computed log Koc** for the whole 515-substance set (VERIFIED). Supplementary Material 2 and 3 of that paper are spreadsheets and are the most machine-readable PMT-relevant resource I located. A separate PMT scoring system exists (Env Sci Eur, https://enveurope.springeropen.com/articles/10.1186/s12302-023-00749-w) — REPORTED, I did not open its SI; worth one pull by whoever audits.
7. **Computed, predominantly.** The regulatory PMT assessments in circulation rest on COSMOtherm log Koc, i.e. a quantum-chemistry-derived label, not measurement. This is a real opportunity *and* a trap: training on COSMOtherm Koc builds a cheap emulator of COSMOtherm, which is defensible as a screening tool but must be labelled as such.
8. KOCWIN (EPI Suite, MCI + fragment corrections — poor for PFAS), OPERA Koc, COSMOtherm (the de-facto regulatory incumbent, not a QSPR).
9. **logKow — DIRECT-ish (INDIRECT strictly).** Koc and Kow are the same thermodynamic family, and his logKow model is trained on fluorinated chemistry where KOCWIN's logKow-based regression breaks. **Dipole moment — INDIRECT** (Koc of ionisable PFAS is driven by electrostatics as much as hydrophobicity). HOMO-LUMO/oxidation/reduction — NONE.
**VERDICT: PURSUE — predict log Koc for fluorinated/partially fluorinated space, explicitly as a vM/M screening flag, with the label provenance (COSMOtherm) stated on the tin. Highest-value regulatory row I found.** CONFIDENCE: VERIFIED on criteria and on the data situation.

### A4. PBT / vPvB and PMT / vPvM overall classification
2. The conjunction: P-and-B-and-T, vP-and-vB, P-and-M-and-T, vP-and-vM. T component: aquatic NOEC/EC10 < 0.01 mg/L, **or** CLP Carc. 1A/1B, Muta. 1A/1B, Repr. 1A/1B/2, STOT RE 1 or 2, or ED HH/ENV Cat. 1. VERIFIED.
3. Both routes. This is the classification that triggers substitution obligations, SVHC candidacy and supply-chain de-selection — commercially the most consequential single label a molecule can carry.
4. **Composite-or-categorical** — a boolean conjunction over three sub-criteria, two of which are themselves thresholds on measured endpoints and one of which (T) is partly a *regulatory classification* rather than a number.
5. **NO as a direct target.** The components are modelable to varying degrees (Koc yes, DT50 sibling-domain, aquatic NOEC weakly, CLP Carc/Muta/Repr categories NO — see note below). The right architecture is to predict components and apply the published decision rule in code. **Do not train a classifier on PBT/PMT labels**: the positive set is small, expert-assigned, and partly circular with structure.
6. Candidate-list / PBT-assessment-list entries on ECHA are browsable but not bulk-downloadable (the scraping prohibition above). **No curated open list of substances assessed against the PMT/vPvM criteria was found** — the CLP PMT/vPvM classes are new enough that harmonised classifications barely exist yet. "None found" is the finding here.
7. **Regulatory-assigned-by-expert-judgement**, explicitly. ECHA PBT conclusions are weight-of-evidence documents.
8. No model; the tools are ECHA's PBT assessment guidance and the OECD QSAR Toolbox for the read-across that fills gaps.
9. **NONE of the seven** for the criterion. Via A3, logKow feeds the M leg.
**VERDICT: DEAD as an ML target; PURSUE as a rule engine on top of predicted components.** CONFIDENCE: VERIFIED on criteria, REPORTED on absence of a curated PMT list (absence is hard to prove — flagging for the auditor).

### A5. Stockholm Convention Annex D — POP screening criteria
2. Annex D screening: persistence (water half-life > 2 months, or soil/sediment > 6 months), bioaccumulation (BCF/BAF > 5000 or log Kow > 5, or other evidence), potential for long-range environmental transport (measured in remote regions, or monitoring data, or atmospheric half-life > 2 days), and adverse effects. Listed PFAS to date: PFOS and derivatives, PFOA and related, PFHxS and related, and long-chain PFCAs (C9–C21) adopted 2025. POPRC continues to work the PFAS family (POPRC-21/22 summaries, https://enb.iisd.org/stockholm-convention-pops-review-committee-21-summary).
3. Both routes, globally binding. The **long-range transport (LRAT) leg is the one that is structurally interesting and that nobody models for PFAS**: it is the criterion under which volatile/neutral fluorinated alternatives (fluorotelomer alcohols, HFOs, HFEs) get caught even when they are not bioaccumulative, because they travel and then degrade to TFA/PFCAs.
4. Composite-or-categorical; LRAT has a continuous component (atmospheric half-life, long-range transport potential / characteristic travel distance).
5. YES-WITH-CAVEATS for the LRAT component — characteristic travel distance from an OECD Pov&LRTP screening tool is deterministic given Kaw, Kow and degradation half-lives, so **this is a composition of models he already has, not a new model**. NO for the criterion.
6. OECD Pov & LRTP Screening Tool (free, Excel/Java, deterministic multimedia model — not a dataset). Annex D dossiers are PDF-only. Licence: UN documents, free to use.
7. Regulatory-assigned-by-expert-judgement for the listing; the LRTP tool output is **computed** from user-supplied partition coefficients.
8. OECD Pov/LRTP tool; descriptors = Kaw, Kow, Koc, three media half-lives.
9. **logKaw — DIRECT, logKow — DIRECT.** The LRTP tool literally takes Kaw and Kow as inputs. **This is the cleanest "composition" win in the whole catalogue: feed two of his seven models into a free published deterministic tool and get out a POP-screening-relevant number (CTD/Pov) for molecules that have never been measured.** The missing input is degradation half-lives (sibling agent's domain).
**VERDICT: PURSUE-IF the fate agent can supply plausible half-lives — then this is a high-credibility downstream product with no new training data required.** CONFIDENCE: REPORTED (criteria from convention text and POPRC summaries; I did not re-open Annex D itself).

### A6. Canada CEPA categorisation / class-based PFAS approach
2. The 1999–2006 DSL categorisation used persistence (air ≥ 2 d, water ≥ 182 d, soil ≥ 182 d, sediment ≥ 365 d), bioaccumulation (BAF/BCF ≥ 5000 or log Kow ≥ 5) and inherent toxicity. Canada's 2024–2025 State of PFAS report instead concludes on **PFAS as a class** (excluding fluoropolymers from the immediate risk-management step while keeping them under consideration).
3. Both routes. Relevant mainly as evidence that **the regulatory direction of travel is class-based, which structurally devalues per-compound hazard models and raises the value of definition/scope classification (see B1).**
4. Composite-or-categorical.
5. NO for the class conclusion. The persistence/bioaccumulation numeric criteria duplicate A1/A2.
6. DSL categorisation results were published as downloadable lists (~23,000 substances) but the fluorinated subset is small and the labels are 20 years old and largely model-derived.
7. **Regulatory-assigned-by-expert-judgement + QSPR-estimated, silently mixed** — the DSL categorisation was done largely with EPI Suite-class models because measured data did not exist. Explicitly conservative.
8. EPI Suite.
9. logKow INDIRECT; rest NONE.
**VERDICT: DEAD as a target; keep as context.** CONFIDENCE: REPORTED.

---

## B. REGULATORY DEFINITIONS AND CLASSIFICATIONS

### B1. OECD 2021 PFAS definition (and the EU restriction's narrower variant)
2. OECD 2021: at least one fully fluorinated methyl (CF3) or methylene (CF2) carbon, without any H/Cl/Br/I attached. **The EU restriction proposal uses the same CF3/CF2 core but *excludes* substances in which the only such group is CF3-X or X-CF2-X′ where X/X′ are not C or F** — i.e. it carves out molecules whose fluorinated carbon is flanked by heteroatoms (because those are expected to be degradable). Scope is stated as **more than 10,000 substances**. VERIFIED via White & Case summary of the RAC final opinion (2 March 2026) and SEAC draft opinion consultation (26 March – 25 May 2026), https://www.whitecase.com/insight-alert/europes-pfas-restriction-proposal-moving-forward. (ECHA's own Q&A PDF would not fetch — client error.)
3. **Both routes, and it is the single most commercially decisive criterion in the catalogue.** A candidate alternative either is or is not in scope, and that boolean determines whether a product line survives. Note the asymmetry: an alternative designed to sit just outside the definition (e.g. a single CF3 bonded to O) passes the EU scope test but may still be PMT, and will still be caught by total-fluorine measurement at 50 ppm.
4. **Composite-or-categorical — but uniquely, it is a pure deterministic function of the structure.**
5. **YES, trivially — and it needs no ML.** This is a SMARTS substructure query, exactly solvable in RDKit. Any ML here would be strictly worse than the rule. **State this plainly: the most important classification in PFAS regulation is not an ML problem.** The genuinely hard residue is UVCBs, polymers and Markush structures with no definite SMILES — and that is *unsolvable by any model*, not just his.
6. EPA CompTox / DSSTox PFAS lists. VERIFIED counts: **PFASMASTER = 12,039 substances, retired, last updated 10 Aug 2021**, replaced by PFASSTRUCT (explicit structures) + PFASDEV (UVCBs). A PFASSTRUCT-family page served **14,735** DTXSIDs with assigned structures, selected by substructural rules; **I could not cleanly resolve which version number that count belongs to — treat the version mapping as UNCERTAIN.** PFASMARKUSH and EPAPFASCAT also exist. The dashboard-api endpoint I tried returned empty; the web UI offers list export but I could not confirm the file format. Curation is documented in Frontiers Env Sci 10:850019 and in a data.gov entry "Assembly and Curation of Lists of PFAS". OECD Global PFAS Database: summary report at https://www.oecd.org/en/publications/summary-report-on-the-new-comprehensive-global-database-of-per-and-polyfluoroalkyl-substances-pfass_1a14ad6c-en.html, ~**4,730 PFAS-related CAS numbers** in the 2018 work and a far larger 2022 database; **it is mirrored into CompTox as list PFASOECD, which is the practical way to get it machine-readable** — the OECD portal itself is report-and-spreadsheet, not an API. REPORTED on the 4,730 figure.
7. **Regulatory-assigned-by-expert-judgement for list membership; computed for the structure test.** Critically, these lists are *inventories*, not measurement sets: they carry identifiers and structures, and only a minority of entries have any attached experimental data. **Anyone who treats "12,039 PFAS in CompTox" as 12,039 data points is wrong, and that is the main misreading risk in this row.**
8. None needed; RDKit SMARTS. The OECD definition has published SMARTS implementations (e.g. in the PFAS-list curation literature and various GitHub repos — REPORTED, I did not enumerate repos).
9. **NONE of the seven.**
**VERDICT: PURSUE as a non-ML scope filter that gates everything else in the platform; DEAD as an ML target.** CONFIDENCE: VERIFIED on definitions and CompTox counts; UNCERTAIN on PFASSTRUCT version numbering.

### B2. Essential use concept
2. Not a threshold. Three-tier judgement: (a) non-essential, (b) substitutable, (c) essential for health/safety or critical societal function with no alternative. Operationalised in the EU restriction as the derogation structure: overarching derogations (para 4), sector/use-specific (para 5), fluoropolymer/PFPE-specific (para 6), most time-limited. RAC rejected most sector derogations except certain PPE and impregnating agents (13.5 years); SEAC was more differentiated, found some unjustified (certain F-gases, CERN), questioned the time-unlimited derogation for pharmaceutical and agrochemical active substances, and recommended interim derogations for eight unassessed sectors (printing, sealing, machinery, other medical, military, explosives, technical textiles, broad industrial). VERIFIED via White & Case.
3. **Alternative route primarily, and it is the actual commercial driver.** Substitution decisions are made on "is there a functional alternative", not on hazard. A screening platform that cannot answer "does a viable substitute exist for *this function*" is not answering the question industry asks. Overlaps the **industrial/technical-applications sibling agent** — flagged.
4. **Composite-or-categorical; genuinely socio-technical, not molecular.**
5. **NO. No ML model of any kind can produce an essential-use determination from a SMILES.** Listing it because the inclusion rule demands it: it matters enormously and is wholly unmodelable from structure. The nearest modelable proxy is functional-property prediction (surface tension, dielectric constant, thermal stability) — sibling domain.
6. The restriction dossier, RAC and SEAC opinions, and the consultation comment database. All PDF/HTML; no structured dataset. Licence: ECHA terms.
7. Regulatory-assigned-by-expert-judgement, entirely.
8. No model. Tools: ECHA derogation assessment, Chemsec Marketplace, SUBSPORT.
9. **NONE of the seven.**
**VERDICT: DEAD for modelling; must appear in the platform as a human-entered field.** CONFIDENCE: VERIFIED on the derogation structure and opinion dates.

### B3. Polymer of Low Concern (PLC) criteria and the fluoropolymer carve-out
2. PLC criteria (OECD-derived, as used in the fluoropolymer debate): number-average MW above ~1,000 Da with low oligomer content (typically < 2 % below 500 Da and < 5 % below 1,000 Da), no reactive functional groups of concern, not cationic, low water extractability, stable under expected conditions, no release of substances of concern across the life cycle. Henry et al. 2018 (Integr Environ Assess Manag, PMID 29424474) argued four fluoropolymers meet PLC; a critical review argued the opposite because the criteria ignore manufacturing emissions and end-of-life.
3. Both routes, but the money is here: **PLC is the argument by which fluoropolymers (PTFE, PVDF, FEP, ETFE) try to stay legal, and it has largely failed in the EU.** VERIFIED: RAC kept fluoropolymers in scope despite acknowledging limited evidence on their mobility/bioaccumulation/toxicity, citing life-cycle emissions of non-polymeric PFAS during production and waste; **SEAC rejected industry requests to exclude fluoropolymers.**
4. **Composite-or-categorical, and crucially it is a property of a *material and its life cycle*, not of a molecule.** MW distribution and oligomer content are properties of a manufacturing process.
5. **NO.** His models run on polymer *repeat units*, which is genuinely useful elsewhere, but PLC turns on MW distribution, residual monomer/oligomer content and process emissions — none of which are functions of the repeat-unit structure. Say so explicitly; this is a place where "works on polymer repeat units" is a capability that does not help.
6. No open dataset. Henry 2018 is a review of four polymers. Public testimony compilations exist (e.g. Vermont legislature H.238 witness submissions, which carry both the Henry review and its critique as PDFs).
7. Regulatory-assigned-by-expert-judgement, and contested — industry-authored vs academic-authored conclusions on the same four materials.
8. No model.
9. **NONE of the seven.**
**VERDICT: DEAD as a target; include as a categorical flag.** CONFIDENCE: VERIFIED on the EU treatment, REPORTED on the PLC criteria numerics.

### B4. Total-fluorine content threshold (50 ppm) as the enforcement proxy
2. The restriction's proposed limit for total PFAS relies on **total fluorine measurement at 50 ppm**, chosen because reference standards for polymeric PFAS do not exist. VERIFIED (White & Case).
3. **Both routes; this is the row where "analytical measurability *is* the regulation".** A fluorine-free alternative is trivially compliant; a partially fluorinated alternative is caught by total-F regardless of how benign it is, because the enforcement method cannot distinguish. **This is a strong argument that the real screening boundary for alternatives is "contains F at all", not "is PFAS".** Push-back on a common premise: optimising a partially fluorinated alternative to sit outside the OECD definition buys little if enforcement is by total fluorine.
4. Process-level / matrix-dependent (an analytical method on an article).
5. **NO** — it is a bulk elemental measurement on a product.
6. n/a.
7. Measured (combustion ion chromatography), but the *threshold* is regulatory-assigned and deliberately conservative.
8. CIC / PIGE.
9. NONE.
**VERDICT: DEAD as a target; high-value as a platform warning flag ("contains fluorine → total-F enforcement risk").** CONFIDENCE: VERIFIED.

---

## C. ENVIRONMENTAL RATING AND SCORING FACTORS

### C1. Radiative efficiency (RE)
2. RE in W m⁻² ppb⁻¹, from the IR absorption cross-section convolved with a radiative kernel. No threshold — a continuous physical property.
3. Alternative route overwhelmingly. The PFAS→PFAS-free substitution in refrigerants, blowing agents, solvents, electronics cover gases and semiconductor etchants is *driven* by GWP, not by PFAS status, and RE is the molecular root of GWP. Also PFAS route for F-gases, SF6, NF3, PFCs.
4. **Single-molecule, and one of the few in the catalogue that is purely so.**
5. **YES — and this is the strongest "new model" candidate in my domain.** RE is a deterministic functional of the computed IR spectrum; it has no matrix, no partner, no expert judgement, and the physics is settled.
6. Hodnebrog 2013 (10.1002/rog.20013) and Hodnebrog 2020 (10.1029/2019RG000691, open at PMC7518032): **>200 compounds with RE, lifetime, GWP(20/100/500), plus ~500 additional absorption spectra and 45 new compounds.** Tables are PDF-only (your prior finding; I did not improve on it). Also WMO Ozone Assessment Appendix A (2018) and Annex (2022), both free PDFs from csl.noaa.gov, which carry RE/lifetime/GWP/ODP tables for halocarbons — **these are a distinct, independently curated source from Hodnebrog and are worth extracting as a cross-check and reference-count booster.** Licence: WMO/UNEP, free. REPORTED.
7. **Mixed but cleanly separable and usually tagged**: measured IR cross-sections for the well-studied species, **computed (DFT) RE for the majority of the 200+**, with Hodnebrog explicitly flagging which. This is unusually good provenance hygiene for this catalogue. Not conservative — these are best estimates.
8. No QSPR incumbent worth the name; the incumbent is *doing the DFT*. That is the opportunity.
9. **Dipole moment — INDIRECT-to-DIRECT** (IR intensity is dμ/dQ, the derivative of exactly the quantity he models; conceptually adjacent, not identical). **HOMO-LUMO gap — WEAK.** BDE — WEAK (C–F stretch frequencies track bond strength). **Honest read: none of the seven predicts RE, but the *infrastructure* he already has — DFT on fluorinated molecules, fingerprints + RDKit descriptors, fine-tuning onto a fluorinated subset — transfers directly, and the target is better-posed than anything on the regulatory side.**
**VERDICT: PURSUE — best-posed new single-molecule target in my domain; requires PDF table extraction, which is cheap.** CONFIDENCE: REPORTED (counts carried from your brief and corroborated by the WMO appendices existing).

### C2. GWP (20/100/500-yr)
2. GWP = f(RE, atmospheric lifetime, molecular weight). Regulatory thresholds are real and bite: EU F-gas Regulation uses GWP 150 / 750 / 2500 cut-offs for specific equipment classes.
3. Alternative route, and **commercially the dominant substitution driver in the gas/refrigerant space — more than PFAS status.** HFO-1234yf replaced HFC-134a for GWP reasons and is itself a PFAS by the OECD definition that degrades to TFA. **That is the crispest "alternative faces a different criterion" example in the catalogue.**
4. **Composite-or-categorical in the weak sense** — a deterministic formula over two modelable components (RE and lifetime). Not a judgement call.
5. **YES-WITH-CAVEATS: model RE (C1) and lifetime (C3), compute GWP.** Do not regress GWP directly — it spans ~5 orders of magnitude and its variance is dominated by lifetime, so a direct GWP model is really a lifetime model in disguise.
6. Same as C1 (Hodnebrog, WMO, IPCC AR6).
7. Derived-from-measurements and computed, mixed, but **tagged**.
8. No structure-based incumbent.
9. Via C1 and C3. **Dipole INDIRECT; everything else NONE.**
**VERDICT: PURSUE-IF C1 and C3 land — then it is free.** CONFIDENCE: REPORTED.

### C3. Atmospheric lifetime / OH reaction rate constant
2. τ in years, derived from k(OH) (and k(Cl), photolysis, ocean uptake for the long-lived PFCs/SF6).
3. Both routes. Note the bimodality: fully fluorinated species (CF4, C2F6, SF6, NF3) have lifetimes of thousands of years because there is no H to abstract; anything with an H or a C=C has a lifetime of days to years. **Structure predicts this almost deterministically, which makes the regression easy and the information content low at the extremes.**
4. Single-molecule.
5. YES-WITH-CAVEATS. **Flagging as overlapping the environmental-fate sibling agent** — atmospheric degradation is arguably theirs. Seam to check.
6. Hodnebrog/WMO as above; plus the NASA/JPL kinetics evaluation (free PDF, ntrs.nasa.gov and jpldataeval.jpl.nasa.gov) which is the authoritative k(OH) compilation with per-reaction references — **the best reference-count source for this endpoint and, as far as I can tell, unexploited by the PFAS ML community.**
7. Measured (laboratory kinetics) for k(OH), **derived** for τ, with JPL giving per-value uncertainty and references. Excellent provenance.
8. AOPWIN (EPI Suite) — fragment-based H-abstraction and addition rate estimation; **known to be poor for fluorinated compounds because fluorine substituents deactivate C–H bonds in ways its fragment corrections handle badly.** That is a documented, exploitable incumbent weakness.
9. **BDE — DIRECT.** H-abstraction rate correlates with C–H BDE (Evans–Polanyi); his BDE model is his best model; and the physics is genuinely the right physics. **HOMO-LUMO gap — INDIRECT** (OH addition to C=C in HFOs tracks frontier orbital energies). **If his BDE model covers C–H as well as C–F bonds, this is the single best mechanistic match between his existing models and an unexploited target in my domain.** Verify that — if it is C–F only, this drops to WEAK.
**VERDICT: PURSUE-IF his BDE model emits C–H BDEs; coordinate with the fate agent on ownership.** CONFIDENCE: REPORTED on JPL, VERIFIED on AOPWIN's nature.

### C4. POCP (photochemical ozone creation potential) — **chased, as instructed**
2. POCP, dimensionless, ethene = 100 in the original Derwent scale (the fluorocarbon values below are on a different, mass-based POCPE scale). **VERIFIED values for fluorinated compounds** (European Fluorocarbons Technical Committee page, sourced to UNEP EEAP 2022 Assessment Report Chapter 6 SI Table 3, https://www.fluorocarbons.org/environment-climate/environmental-impact/photochemical-ozone-creation-potential):
 - HFC-32 (CH2F2) 0.30 NW-Europe / 0.12 US-urban; HFC-125 0.02/0.01; HFC-134a 0.06/0.02; HFC-152a 0.70/0.27; HFC-227ea 0.01/<0.01
 - **HFO-1234yf 7.32/4.23; HFO-1234ze(E) 5.60/2.88; HFO-1336mzz(E) 0.98/0.39; HFO-1336mzz(Z) 2.90/1.35; HCFO-1233zd(E) 0.55/0.21**
3. Alternative route specifically. POCP is a regulated concern under VOC/air-quality law and under EU F-gas replacement scrutiny. **The finding that matters: the saturated HFCs are essentially inert (POCP ≈ 0.01–0.7) while the unsaturated HFOs — the designated low-GWP *alternatives* — are 10–700× higher. The substitution that fixes GWP creates a POCP and TFA problem.** This is a textbook regrettable-substitution signature and the platform should surface it.
4. Single-molecule (given fixed scenario conditions) but **scenario-dependent**: the same molecule has two POCP values depending on NW-European vs US-urban NOx regime, so it is formally a (molecule × airshed) pair.
5. **NO, not with open data — the dataset is roughly 10 fluorinated compounds.** The broader POCP literature covers a few hundred hydrocarbons/VOCs (Derwent, Jenkin) but almost no fluorinated species. **This is the clearest "important but unmodelable for lack of data" row in my domain.** The physics is a trajectory model over an explicit mechanism (MCM), not a property, so even with more compounds a direct QSPR would be questionable; the modelable upstream quantity is k(OH) (C3).
6. UNEP EEAP 2022 Chapter 6 SI Table 3 (free PDF via ozone.unep.org) — ~10 fluorinated compounds. Derwent/Jenkin POCP compilations (Atmos Environ) cover ~100+ VOCs with very few organofluorines; paywalled in places. **Total fluorinated POCP values I could locate: ~10. Distinct independent references: effectively 1–2 (EEAP 2022 and the Jenkin/Derwent MCM work behind it).** "Essentially none found" is the honest verdict.
7. **Computed** — POCPs are MCM box/trajectory model outputs, not measurements. Not conservative; best-estimate.
8. The Master Chemical Mechanism / photochemical trajectory model. Descriptors: full explicit degradation mechanism — i.e. not descriptors at all.
9. **NONE of the seven directly. BDE and HOMO-LUMO feed k(OH) which feeds POCP — INDIRECT at two removes.**
**VERDICT: DEAD as an ML target (n≈10); PURSUE as a hard-coded lookup table of ~10 values in the platform, because the HFO vs HFC contrast is a genuine screening insight.** CONFIDENCE: VERIFIED on the values.

### C5. ODP (ozone depletion potential)
2. ODP relative to CFC-11 = 1. Montreal Protocol thresholds are effectively zero-tolerance for controlled substances.
3. Both routes historically; **largely a solved/non-issue for current PFAS and their alternatives, because ODP requires Cl or Br and modern PFAS/HFOs have neither.** Push-back: ODP is a criterion everyone lists and that actually does nothing for PFAS screening. The exception is HCFO-1233zd(E) and other Cl-containing transitional alternatives, which have small non-zero ODP.
4. Single-molecule (given stratospheric chemistry).
5. YES-TRIVIALLY-AND-POINTLESSLY: ODP ≈ 0 unless the molecule contains Cl or Br. A one-line rule beats any model.
6. WMO Ozone Assessment Appendix A (2018) / Annex (2022), free PDFs, with ODP for ~100 halocarbons.
7. Mixed measured/computed; **deliberately conservative** semi-empirical ODPs exist alongside model-derived ones.
8. WMO semi-empirical ODP method.
9. NONE.
**VERDICT: DEAD — include as a Cl/Br presence rule, not a model.** CONFIDENCE: REPORTED.

### C6. TFA (trifluoroacetic acid) and PFCA formation yield from degradation
2. Molar yield of TFA or of a PFCA per molecule of parent degraded. Now a hard regulatory quantity: **TFA is in the new EU 25-PFAS surface-water sum with a relative potency factor of 0.002 relative to PFOA** (see F2) — VERIFIED.
3. **Alternative route, and this is the row that kills the most alternatives.** HFO-1234yf, HFC-134a, many HFEs and several pharmaceutical/agrochemical CF3 groups degrade to TFA, which is ultra-mobile, essentially non-removable by any water treatment, and now regulated. **An alternative's TFA yield is arguably a more decisive screening criterion than its own hazard profile.**
4. Single-molecule in principle (yield is a property of the degradation mechanism), but mechanism-dependent, so in practice **composite**.
5. **YES-WITH-CAVEATS, and this is an under-served target.** The structural rule is largely "does the molecule contain a CF3 attached to a carbon that will become a carboxyl, with no further degradation pathway" — closer to a substructure rule than a regression. Quantitative yields exist for only a few dozen compounds.
6. No consolidated open dataset found. Yields are scattered through atmospheric chemistry papers and the UNEP EEAP assessments. **"None found" as a single compiled machine-readable set — flagging as a genuine gap and as partly the environmental-fate sibling's territory.**
7. Mixed: measured smog-chamber yields for the major refrigerants, expert-judged/assumed (often 100 %) for everything else. **The regulatory numbers are deliberately conservative — unit yield is commonly assumed.**
8. No model; mechanism reasoning and the MCM.
9. **NONE of the seven.** BDE could in principle rank which bonds break first — WEAK-to-INDIRECT.
**VERDICT: PURSUE-IF framed as a substructure-based TFA-precursor flag rather than a yield regression; coordinate with the fate agent.** CONFIDENCE: VERIFIED on the EU RPF, REPORTED on the chemistry.

### C7. Cumulative energy demand / LCA impact categories
2. CED (MJ-eq/kg), GWP100 (kg CO2-eq/kg), acidification, eutrophication, human toxicity (USEtox CTUh), ecotoxicity (CTUe), per functional unit.
3. Alternative route. CED and cradle-to-gate GWP are what sustainability teams compare when choosing between a fluorinated and a non-fluorinated option, and fluorochemical synthesis is energy- and HF-intensive, which usually counts against fluorinated options.
4. **Process-level.** Determined by synthesis route, feedstocks, yields and energy mix — not by the product molecule.
5. **NO for the impact categories (process-level).** YES-WITH-CAVEATS for the *characterisation factors* inside USEtox, which are built from Kow, Koc, Kaw, degradation half-lives and toxicity — i.e. **USEtox CFs are a composition of properties he models.** That is the only ML-reachable piece.
6. ecoinvent (commercial licence, not open), USEtox (free, with a published CF database of ~3,000 substances, few fluorinated). ELCD/EF databases are free but coarse.
7. **Mixed-and-untagged, and the worst provenance in the catalogue** — LCI datasets blend measurement, proxy processes, stoichiometric estimates and expert allocation choices with no per-value flags.
8. USEtox (descriptors: partition coefficients and half-lives — again his models' outputs).
9. **logKow DIRECT, logKaw DIRECT** into USEtox CF calculation. Everything else NONE.
**VERDICT: BACKLOG — USEtox CF generation for un-measured fluorinated compounds is a legitimate niche product, but it is downstream and the demand is unproven.** CONFIDENCE: REPORTED.

---

## D. ALTERNATIVES-ASSESSMENT FRAMEWORKS

### D1. GreenScreen for Safer Chemicals (v1.4)
2. **18 hazard endpoints, VERIFIED from the v1.4 guidance (https://www.cleanproduction.org/images/ee_images/uploads/resources/GreenScreen_Guidance_v1_4_2018_01_Final.pdf): human health (12) — carcinogenicity, mutagenicity/genotoxicity, reproductive tox, developmental tox, endocrine activity, acute mammalian tox, systemic/organ tox, neurotoxicity, skin sensitisation, respiratory sensitisation, skin irritation, eye irritation; ecotoxicity (2) — acute and chronic aquatic; environmental fate (2) — persistence, bioaccumulation; physical (2) — reactivity, flammability.** Benchmark 1–4 scoring applied top-down: BM-1 if any of five criteria (PBT, vPvB, vPT, vBT, or High Group I human toxicity); BM-2 if any of seven (e.g. High P + High B, High flammability, High reactivity); BM-3 if any of four (Moderate P or B, Moderate ecotox); BM-4 requires Low across P, B, ecotox, Group I/II/II* human tox and physical hazards.
3. **Alternative route, and this is the framework that actually governs commercial substitution** — it is embedded in retailer and brand chemicals policies, so a BM-1 score removes a substance from supply chains faster than any regulation.
4. **Composite-or-categorical** — a 4-level ordinal built from 18 three-to-four-level hazard ratings via an explicit decision tree.
5. **NO for the Benchmark score.** YES to varying degrees for individual endpoints. **But the decisive point for this platform: GreenScreen explicitly assigns a "DG" (data gap) only after measured data, estimated data *and expert judgement* have all been explored, and an authoritative-list hit outranks data. A model output is "estimated data", which sits below authoritative lists and expert judgement in the hierarchy. So a model can fill GreenScreen gaps but cannot change a GreenScreen score that an authoritative list already drives** — and PFAS are on those lists. Push-back: supplying better predictions does not move the GreenScreen needle for PFAS; it only helps for novel alternatives with no list entries, which is actually the useful case.
6. Full GreenScreen assessments are mostly behind licensed/certified-assessor paywalls; **GreenScreen List Translator results are partly public via Pharos (pharos.habitablefuture.org), which also mirrors hazard lists.** Criteria annexes (Annex 2, Annex 5, Annex 12) are free PDFs. **No open set of GreenScreen-scored fluorinated compounds with per-endpoint labels was found.**
7. **Regulatory-assigned-by-expert-judgement + authoritative-list-derived, with explicit conservatism built in** ("when authoritative lists conflict, the most conservative result is used"; "a structural alert alone can support a higher hazard level, but a lack of one does not justify a Low rating"). **That last clause is important: GreenScreen's own rules forbid using a negative model prediction to assign Low hazard. It is formally asymmetric, and any model marketed into it must be too.**
8. No model. The tools are the GreenScreen decision logic, Pharos, and the authoritative lists.
9. **NONE of the seven.**
**VERDICT: BACKLOG — framework matters commercially, but its evidence hierarchy structurally discounts model output, and there is no open labelled set.** CONFIDENCE: VERIFIED.

### D2. EPA Safer Choice / Safer Chemical Ingredients List (SCIL)
2. Not a threshold — a curated list of ingredients, organised by functional-use class, judged safer than conventional ones within that class, with green-circle/yellow-triangle status. **VERIFIED: 965 chemicals on the CompTox mirror (list SCILFULL).** EPA has removed PFAS from SCIL (a 2024 action removed one PFAS while adding nine chemicals).
3. **Alternative route, and the *functional-use class* structure is the important part**: SCIL answers "what can replace X *as a surfactant*", not "what is safe". That is functional substitution in operational form.
4. Composite-or-categorical.
5. **NO** for list membership. **But the functional-class structure suggests a modelable task nobody frames this way: predict functional class (surfactant / solvent / chelator / polymer) from structure, then rank within class on hazard.** That is a real, buildable, under-served capability — and for PFAS it is exactly the question (what else gives me this surface tension / this thermal stability). **It depends on functional-property models he does not have — flagging as the industrial/technical-applications sibling's domain.**
6. SCIL is downloadable from EPA and mirrored as CompTox SCILFULL (965 substances, page last updated Aug 2026). Public domain. **Fluorinated count: effectively zero by design, since PFAS are excluded** — so it is useless as a *training* set for fluorinated chemistry and useful only as a target inventory of candidate replacements.
7. **Regulatory-assigned-by-expert-judgement.** EPA's own criteria-based review; not a measurement set.
8. No model.
9. NONE.
**VERDICT: BACKLOG as a target inventory (not training data); the functional-class prediction idea is PURSUE-IF and belongs to a sibling.** CONFIDENCE: VERIFIED on the 965 count.

### D3. Functional substitution analysis / substitution assessment tools (TCO, SUBSPORT, IC2 alternatives assessment)
2. No threshold. Decision frameworks: define the function, identify candidates that deliver it, compare hazard, exposure, performance, cost and life-cycle. TCO Certified bans PFAS in covered IT product categories outright.
3. Alternative route. **TCO-type procurement specifications are, in practice, a faster PFAS-elimination mechanism than REACH, because they are contractual.**
4. Composite-or-categorical / process-level.
5. **NO.** Entirely a human framework. Listed because it matters and is unmodelable.
6. SUBSPORT substitution case-story database (free, hundreds of cases, text), OECD Substitution and Alternatives Assessment Toolbox (free portal, links not data). **No structured dataset.**
7. Regulatory-assigned-by-expert-judgement.
8. None.
9. NONE.
**VERDICT: DEAD for modelling; platform should link out.** CONFIDENCE: REPORTED.

---

## E. WATER-TREATMENT REMOVABILITY

### E1. GAC — Freundlich capacity parameters via Polanyi potential theory — **the find of this assignment**
2. Freundlich isotherm capacity parameter K (and exponent 1/n) for PFAS on granular activated carbon; Polanyi-theory-correlated.
3. Both routes, and operationally the most-asked question in the field ("will GAC take it out, and for how long"). For alternatives the inverse matters: a mobile, poorly-adsorbing alternative (short-chain, TFA-like) is *worse* for drinking-water utilities even if it is less toxic — the classic PMT trap, and it is where treatability becomes a screening criterion in its own right.
4. **Two-body** — needs the carbon. Polanyi theory's value is that it factors the pair into a carbon-specific correlation curve × an adsorbate-specific molar-volume/solubility term, which is precisely what makes it ML-tractable.
5. **YES. This is my top treatment-side recommendation.** The Polanyi formulation reduces the adsorbate side to a small number of molecular quantities (molar volume, solubility/activity), so a model predicting the adsorbate term from structure composes with a measured carbon curve. And unlike the AEX control case (9 compounds), the compound count here is large.
6. **EPA ScienceHub: "Polanyi Potential Theory PFAS Results", DOI 10.23719/1528436. One XLSX, `SCIHUB - Burkhardt_Polanyi.xlsx`, direct URL https://pasteur.epa.gov/uploads/10.23719/1528436/SCIHUB%20-%20Burkhardt_Polanyi.xlsx. Licence: EPA ScienceHub licence, public access level. Contains Freundlich isotherm capacity parameters for 428 PFAS estimated via Polanyi potential theory, plus Hamiltonian/Markov-chain-Monte-Carlo outputs.** Companion paper Burkhardt et al. 2023, J Water Process Eng 53:103691, DOI 10.1016/j.jwpe.2023.103691, 61 references. Catalogue entry VERIFIED at https://catalog.data.gov/dataset/polanyi-potential-theory-pfas-results. **The file itself I could NOT download — pasteur.epa.gov is refused by this session's proxy (403). Compound count 428 is REPORTED from the catalogue metadata, not VERIFIED from the file. Distinct independent references: unknown; the 61-item reference list of the paper is an upper bound and the number of distinct *isotherm studies* behind the 428 is the key unknown. This is the single most important verification task I am handing back.**
7. ⚠️ **The provenance caveat is severe and must not be lost: these are "estimated with Polanyi Potential Theory", i.e. QSPR/theory-estimated, not measured.** 428 compounds almost certainly cannot have 428 measured isotherms — the realistic structure is a modest set of measured isotherms anchoring a correlation that was then *extrapolated* to 428 PFAS. **If so, training on it yields an emulator of Polanyi theory, which is of limited scientific value and must never be presented as predicting measured capacity.** Treat "428" as the extrapolation count and find the measured subset. **Flag to auditor: this is exactly the "silent mixing" failure the brief warns about, and the dataset's own title tells you it is estimates — the risk is a downstream reader seeing "428 PFAS GAC dataset".**
8. Polanyi/Dubinin correlation (descriptors: molar volume, aqueous solubility, adsorption potential); Magnuson 2006 QSPR for GAC removal; Crittenden isotherm correlation. Separately, LSER-based ML for PFAS adsorption on ACs in complex matrices exists (ACS EST Water 5(1):479, paywalled — REPORTED).
9. **logKow — INDIRECT** (hydrophobicity drives the carbon partition; Polanyi uses solubility, which logKow proxies). **Dipole — WEAK.** Molar volume is an RDKit descriptor he already computes, not a model output. **Honest assessment: his seven models add less here than the raw RDKit descriptor set does; the dataset is the asset, not the model fit.**
**VERDICT: PURSUE-IF the measured subset can be separated from the Polanyi extrapolation — then it is the largest treatment dataset in the catalogue by an order of magnitude. If it is 428 extrapolations off a handful of isotherms, BACKLOG.** CONFIDENCE: REPORTED (dataset existence and metadata VERIFIED; contents not opened).

### E2. GAC breakthrough / bed volumes to breakthrough
2. Bed volumes treated to a defined breakthrough fraction (e.g. 10 % of influent, or the MCL).
3. Both routes; this is the number utilities budget against.
4. **Process-level and matrix-dependent** — depends on EBCT, carbon type, influent concentration, competing DOC and co-occurring PFAS. Full-scale modelling work exists (PMC8864563).
5. **NO as a molecular target.** Breakthrough is a transport simulation (PSDM/HSDM) output taking isotherm parameters as *inputs*. **The right decomposition: model the isotherm (E1), then run the established transport model. Attempting to regress bed volumes from SMILES would be fitting plant design, not chemistry** — and would silently encode DOC and EBCT into the molecule. Worth saying explicitly, because this is the shape of mistake that looks productive.
6. Full-scale utility datasets exist in EPA work; heterogeneous and matrix-confounded.
7. Measured but matrix-confounded, untagged for competing-sorbate effects.
8. EPA PSDM / AdDesignS; descriptors = isotherm parameters + plant parameters.
9. NONE directly (via E1 only).
**VERDICT: DEAD as an ML target; correct as a simulator downstream of E1.** CONFIDENCE: REPORTED.

### E3. Anion-exchange resin selectivity — **control case, not re-opened**
Per instruction I did not re-open EPA 10.23719/1529095. I searched specifically for a larger PFAS/IX selectivity set and **found none** — so the 9-compound × 3-resin figure dataset stands as the largest open quantitative PFAS IX selectivity resource I can identify. **Its log-linearity in chain length is the catalogue's control: if a new model cannot beat `n_CF2` on this, the approach is not adding information.** Worth keeping as a published benchmark table. Separately, IX *capacity* (eq/L) is a resin property, not a molecular one — single-model NO. VERDICT: BACKLOG (control case). CONFIDENCE: REPORTED (inherited VERIFIED status from your brief; my contribution is only the negative search result).

### E4. NF / RO rejection
Not re-derived — your 2,517-row / 37-compound / 118-membrane / 62-study set stands, with the median-rejection 0.948 ceiling effect and SI already shipping logP and dipole_debye. **Two observations I can add: (a) the ceiling effect is not a nuisance, it is the finding — for NF/RO the answer is "yes" for almost everything above ~C4, so the only informative region is small, mobile, low-MW species (TFA, PFBA, PFPrA), which is where the data are thinnest and where the regulatory pressure now is; (b) because the incumbent SI already carries two of his seven features, the only defensible claim is improved *fluorinated-specific* logP and dipole, not a new capability.** Property type: two-body. ML: YES-WITH-CAVEATS (ceiling-censored regression; consider modelling log(1−R)). logKow DIRECT, dipole DIRECT, logKaw NONE. **VERDICT: PURSUE-IF reframed on log(1−R) and focused on the small-molecule tail.** CONFIDENCE: REPORTED (inherited).

### E5. Foam fractionation enrichment — **chased**
2. Enrichment factor (EF) / enrichment ratio, and removal %; mechanistically governed by the air–water interfacial adsorption coefficient Kaw(interfacial), i.e. Γ/C.
3. Both routes. Foam fractionation is the fastest-growing PFAS concentration technology (SERDP/ESTCP-funded), and its selectivity is the mirror image of GAC's: it works best on the most surface-active (long-chain, sulfonate) species and fails on short-chain/TFA. **So it shares GAC's blind spot, which means mobile alternatives are untreatable by *both* leading technologies — a genuine cross-cutting screening conclusion.**
4. **Two-body / process-level** (needs gas flux, column geometry, co-surfactants, ionic strength).
5. **YES-WITH-CAVEATS for the underlying Kaw(interfacial); NO for plant EF.** The interfacial coefficient is a well-defined molecular partition coefficient and is the right target.
6. **Brusseau et al. 2025, Water Research, "Quantifying the adsorption of PFAS and hydrocarbon surfactants at the air–water interface: a systematic review and meta-analysis", DOI via ScienceDirect S0043135425008607. VERIFIED from the publisher page: 74 studies included — 27 physical-based PFAS studies across six methods, 10 surface-science/molecular-modelling PFAS studies, 38 hydrocarbon-surfactant studies. Compiles adsorbed concentrations and Kaw values, with EF and R values in Table 1. Paywalled; SI referenced (Table SI-1) but the page does not state that a compiled machine-readable database is provided, and no per-compound count is given. Distinct PFAS compound count: NOT STATED — this is a real gap and I could not resolve it without the paywalled SI.** Second lead: **Molecular Dynamics prediction of KH, Kiw and Kia for 82 legacy and emerging organic contaminants at the water–air interface, ES&T 2023, 57(15):6296 — 82 compounds, computed labels, fluorinated subset unknown.** Third: your unpulled leads 10.1039/d5ew00440c (RSC, would not fetch — client error) and 10.1111/gwmr.70067 remain unpulled.
7. **Mixed-and-untagged across the worst possible span**: the meta-analysis explicitly pools surface-science *measurements*, molecular-modelling *simulations*, and environmental-*application* results in one synthesis. Pooling a measured Γ with an MD-simulated Kia with a field EF is exactly the silent mixing to flag. The MD dataset is cleanly computed, which is better provenance but a different target.
8. Gibbs adsorption isotherm from surface-tension measurement; Brusseau's own Kaw correlations with chain length.
9. **logKaw — INDIRECT, not DIRECT.** Important distinction the auditor should check: his logKaw is the *bulk* air–water partition coefficient (Henry's law), whereas foam fractionation is governed by *interfacial* adsorption (Γ/C, a surface excess). They are correlated for surfactants but are different physical quantities, and conflating them would be a substantive error. **logKow — INDIRECT. Dipole — WEAK.**
**VERDICT: PURSUE-IF the Brusseau SI yields a per-compound table with ≥40 distinct PFAS and separable provenance; otherwise BACKLOG. The bulk-vs-interfacial distinction must be stated.** CONFIDENCE: VERIFIED on the study counts, UNCERTAIN on compound count (not stated by the source).

### E6. Supercritical water oxidation (SCWO) — **chased**
2. Destruction and removal efficiency (DRE, %) and defluorination (% F as fluoride); operating envelope ~400–600 °C, >22 MPa.
3. Both routes. SCWO is the leading destruction technology for concentrated PFAS waste streams (spent regenerant, foam concentrate, AFFF).
4. **Process-level.** DRE is a function of temperature, residence time, oxidant ratio and reactor design far more than of molecular identity — reported DREs are routinely >99.99 % for everything tested.
5. **NO.** Two independent reasons: (a) the labels are censored at the top (>99.99 % for essentially all compounds, so near-zero variance — the same ceiling pathology as NF/RO but worse); (b) the compound count is tiny. **Published SCWO work (e.g. ACS EST Water 2022, 2c00548; Env Sci: Water Res Technol / PMC10428202) tests AFFF and a handful of individual PFAS.** I could not find any per-compound SCWO dataset of meaningful size; **the honest number is "order of 5–20 compounds across the whole literature, mostly measured in mixtures rather than singly".**
6. **None found as a dataset.** Reviews only (PMC9778349 — served CAPTCHA, could not read; npj Clean Water s41545-025-00457-3 — would not fetch). A QSAR for organic-pollutant removal in supercritical water based on degradation temperature exists (PMC5811420) but is **not PFAS** and uses degradation temperature as the endpoint — flagging it as a misleading near-match an auditor might otherwise accept.
7. Measured (DRE/defluorination), but reported at method detection limits and **effectively censored**; mixture-based, so per-compound attribution is weak.
8. No model.
9. **BDE — mechanistically the right physics but NONE in practice for want of data.** This repeats your thermal-destruction finding exactly: the best mechanistic fit in the catalogue has the least data.
**VERDICT: DEAD — ceiling-censored labels and n≈10. Say so plainly; this is a technology that matters and cannot be modelled.** CONFIDENCE: REPORTED (negative result; I could not open two key reviews, so an auditor should re-check whether a per-compound SCWO table exists).

### E7. Plasma destruction
2. Removal %, energy per order of magnitude removed (EE/O), defluorination %.
3. Both routes; plasma is matrix-interface-driven (bubbles, air–water interface), so **its selectivity mirrors foam fractionation's — surface-active species are destroyed preferentially, short-chain poorly.** Same blind spot again.
4. Process-level / two-body (reactor-specific).
5. **NO.** Compound counts in the single digits to low tens per study; reactor-specific; no standardised metric. Listed as unmodelable.
6. **None found.** SERDP/ESTCP project reports (free PDFs) are the best source and are per-project, not per-compound.
7. Measured, reactor-confounded, untagged.
8. None.
9. **logKaw INDIRECT** (interfacial enrichment governs plasma efficacy — a real mechanistic link, unusable for lack of data).
**VERDICT: DEAD.** CONFIDENCE: REPORTED.

### E8. Electrochemical oxidation (boron-doped diamond) — **chased, and better than expected**
2. Pseudo-first-order removal rate constant k (s⁻¹), defluorination %, current density requirement.
3. Both routes.
4. **Two-body / process-level** (electrode material, current density, electrolyte), but with a clear molecular-structure dependence.
5. **YES-WITH-CAVEATS — the best-posed of the destruction technologies, and the only one with a reported quantitative structure–activity correlation.** VERIFIED from a 2025 BDD review (ScienceDirect S2213343725017403): pseudo-first-order rate constants are given in running text (PFOA 1.27×10⁻³ s⁻¹, PFOS 1.78×10⁻³ s⁻¹), roughly **20–25 distinct named PFAS** are covered (PFBA, PFHxA, PFOA, PFNA, PFDoA, PFBS, PFHxS, PFOS, several fluorotelomer sulfonates/carboxylates, HFPO-DA/GenX, HFPO-TA, HFPO-TeA, plus class-level C4–C14 PFCA groupings), across **28 distinct studies cited in Table 1**. Structure dependence is explicit: chain length matters, **sulfonates degrade faster than carboxylates**, ether bonds change behaviour, and the review reports a **"strong correlation between PFAS removal and log n-octanol–water partitioning coefficient, r = 0.8"**, though not as a formal model. A dedicated structure-dependence study exists (Env Res 2024, 10.1016/j.envres.2024.118103, "Structural dependence of PFAS oxidation in a boron doped diamond-electrochemical system") — ResearchGate would not fetch; **REPORTED, and this is a priority pull.**
6. **No compiled machine-readable dataset — the rate constants are scattered in review prose and in ~28 primary papers. 20–25 compounds, ~28 references. A compilation would have to be built by hand.** That is 20–25 rows: too few to train, enough to validate a mechanistic hypothesis.
7. **Measured**, but across heterogeneous cells, current densities and electrolytes, so **effectively mixed-and-untagged on the process dimension** — the single biggest obstacle, worse than the compound count.
8. No QSAR. The de-facto incumbent descriptor is **logKow (r = 0.8)** and chain length.
9. **logKow — DIRECT** (it is literally the reported incumbent descriptor, r = 0.8, and his model is a fluorinated-specific logKow). **Oxidation potential — DIRECT and mechanistically the right quantity**: direct anodic electron transfer from the PFAS headgroup is the rate-determining step on BDD, so the one-electron oxidation potential is the correct physical descriptor and **nobody appears to have used it.** **BDE — INDIRECT** (post-decarboxylation C–F cleavage). **This is the only row in my domain where two of his seven models are both directly mechanistically apt and the published incumbent is a weaker descriptor.**
**VERDICT: PURSUE-IF he is willing to hand-build a ~25-compound table — then it is a short, defensible, publishable mechanistic paper (oxidation potential vs logKow as predictors of BDD rate constants), not a product. Scientifically the most attractive small target I found.** CONFIDENCE: VERIFIED on the review's contents; REPORTED on the structure-dependence primary paper.

### E9. UV-sulfite reductive defluorination
Not re-derived — the Bentel deF% set (34 structures / 30 values; PFCA deF% flat at 51–59 % across n=2–10) stands. **One addition that strengthens your read: the flatness across chain length is itself the result — it says deF% is governed by the headgroup and the terminal/branching structure, not by n, which is the *opposite* of every sorption and IX endpoint in this catalogue.** That makes it the one treatment endpoint where chain length is not the dominant descriptor, and therefore the one where a structure-aware model could beat the trivial baseline — on 30 values. **Reduction potential — DIRECT** (hydrated-electron attack is a reduction; the one-electron reduction potential is the correct descriptor). **BDE — DIRECT** (C–F cleavage). **VERDICT: PURSUE-IF — tiny n but the only endpoint where his reduction-potential and BDE models are both directly apt and the trivial baseline fails. Treat as a mechanistic validation case for the BDE model, not a product.** CONFIDENCE: REPORTED (inherited).

### E10. Hydrothermal alkaline treatment (HALT), sonolysis, pyrolysis/incineration
2. Defluorination %, mineralisation %, required temperature (incineration: >1,000 °C claimed for PFAS mineralisation; the number is contested and partly regulatory-assigned).
3. Both routes; incineration is the dominant real-world disposal route and the least characterised.
4. Process-level.
5. **NO.** Your finding that thermal destruction has **only 2 compounds** is consistent with everything I found; HALT and sonolysis are similar or worse. **Listed as explicitly unmodelable: the mechanistically best-matched endpoint for his best model has effectively no data. That is a finding worth stating in the final catalogue as a headline, not a footnote.**
6. **None found.** Incineration PIC (products of incomplete combustion) work exists but is matrix-level.
7. Measured, n≈2; the incineration temperature criterion is **regulatory-assigned-by-expert-judgement and deliberately conservative.**
8. None.
9. **BDE — DIRECT mechanistically, NONE practically.**
**VERDICT: DEAD, with the caveat that it is the highest-value DEAD row — if 50 compounds of thermal defluorination data ever appeared, it would become the top target. Worth a standing watch, not work.** CONFIDENCE: REPORTED.

### E11. Precursor transformation during treatment (a criterion nobody models)
2. Whether a polyfluorinated precursor converts to a terminal PFCA/PFSA during treatment, increasing measured PFAS.
3. **Alternative route specifically.** A polyfluorinated "alternative" can pass targeted monitoring and then generate regulated terminal products in the plant or the environment. This is the treatability analogue of C6 (TFA yield).
4. Composite; process-level.
5. **YES-WITH-CAVEATS as a substructure-based precursor flag (does the molecule contain a perfluoroalkyl chain terminating in a transformable moiety); NO as a yield.** Overlaps the **environmental-fate sibling** heavily — flagged.
6. TOP-assay literature (see G3). No compiled set.
7. Measured in aggregate (as ΔPFAA), not per-compound.
8. None.
9. NONE of the seven.
**VERDICT: BACKLOG; sibling seam.** CONFIDENCE: UNCERTAIN.

---

## F. DRINKING-WATER AND ENVIRONMENTAL QUALITY CRITERIA

### F1. US federal MCLs — **current status matters, and it changed**
2. **April 2024 NPDWR: PFOA 4.0 ng/L, PFOS 4.0 ng/L, PFHxS 10 ng/L, PFNA 10 ng/L, HFPO-DA (GenX) 10 ng/L, and a Hazard Index of 1 for mixtures of PFHxS, PFNA, HFPO-DA and PFBS. VERIFIED that this has since been partly unwound: on 18 May 2026 EPA proposed (a) retaining the 4 ppt PFOA and PFOS MCLs, (b) extending the compliance deadline from April 2029 to April 2031 via an exemption framework, and (c) rescinding the regulatory determinations and MCLs for PFHxS, PFNA, HFPO-DA and the Hazard Index. Public hearing 7 July 2026, comments closed 20 July 2026** (https://www.ballardspahr.com/insights/alerts-and-articles/2026/06/epa-rolls-back-pfas-regulations-states-fill-the-gap; original rule at https://www.federalregister.gov/documents/2024/04/26/2024-07773/pfas-national-primary-drinking-water-regulation). **Anyone quoting the five-MCL rule as current is out of date; state PFAS standards are now the binding constraint in many jurisdictions.**
3. Both routes. The MCL is what makes PFAS a cost item for utilities, and hence what drives the treatment market.
4. **Composite-or-categorical — and note the direction of causation runs the wrong way for modelling: the MCL is set by a reference dose plus a relative source contribution plus feasibility and cost, so it is partly an economic number.** It is not a property of the molecule.
5. **NO, and emphatically.** There are **two** molecules with current federal MCLs. There is no conceivable ML target here. Listed because the inclusion rule requires it and because its absence from a "complete map" would be conspicuous.
6. Federal Register (public domain). State standards are compiled by ITRC and by several trackers — tens of values across tens of states, **regulatory-assigned and mutually inconsistent, which is itself the finding.**
7. **Regulatory-assigned-by-expert-judgement, and explicitly non-scientific in part**: MCLs incorporate feasibility and cost-benefit, and the underlying health basis for PFOA/PFOS is **epidemiological**. Deliberately conservative throughout.
8. None.
9. **NONE of the seven.**
**VERDICT: DEAD as a target; mandatory as a platform reference field with a date stamp, because the values move.** CONFIDENCE: VERIFIED.

### F2. EU environmental quality standards — Directive (EU) 2026/805, and the RPF scheme
2. **VERIFIED (https://www.cehtra.com/post/focus-on-directive-eu-2026-805-revision-of-water-quality-standards-and-monitoring-mechanisms): surface water — an EQS on the sum of 25 PFAS expressed as PFOA-equivalents; groundwater — a standard on the sum of the 20 PFAS from the Drinking Water Directive, plus a stricter 0.0044 µg/L limit on the sum of four (PFHxS, PFOS, PFOA, PFNA). TFA is included in the 25-PFAS surface-water sum with an RPF of 0.002 relative to PFOA. No individual TFA standard yet; the Commission must consider one at the next review. Implementation timeline runs 2027–2039.**
3. Both routes, and **this is the most consequential row in section F**, for two reasons. First, the PFOA-equivalence scheme means a substance's regulatory weight is a *number assigned to it*, so **getting onto the list with an RPF is the regulatory event, not the toxicology.** Second, **TFA's inclusion at RPF 0.002 formally regulates the degradation product of the entire HFO/HFC alternative portfolio and of many CF3-containing pharmaceuticals and agrochemicals — which is precisely the "alternative faces a different criterion" case.**
4. **Composite-or-categorical.** A weighted sum with 25 expert-assigned weights.
5. **NO for the EQS. For the RPFs themselves: NO — 25 values, each derived by expert comparison of toxicological reference points, several by read-across.** This is the row where "regulatory-assigned-by-expert-judgement" is the whole content. **Worth pushing back on a plausible-sounding idea: predicting RPFs from structure would be learning a committee's read-across decisions, dressed as toxicology.**
6. Directive text in the Official Journal (free, authoritative — I read a secondary summary, not the Annex, so the **per-substance RPF table is NOT verified by me and is the one thing an auditor should pull**). SCHEER opinion on the PFAS EQS derivation (https://health.ec.europa.eu/document/download/c49f57e2-c880-4b47-852d-7bcb27aa3b4b_en) and a Concawe critique of the derivation exist — both free PDFs, both unread by me.
7. **Regulatory-assigned-by-expert-judgement, deliberately conservative.** The EFSA 4-PFAS sum TWI that underpins much of this is itself a conservative grouping decision; RIVM published a memorandum on implementing it.
8. EFSA 2020 sum-of-four approach; EPA's 2024 PFAS mixtures framework (https://www.epa.gov/system/files/documents/2024-04/final-pfas-mix-framework-3.25.24_final-508.pdf) — **VERIFIED: it adopts dose addition as default based on shared adverse outcomes rather than shared mode of action, and sets out hazard index/TOSHI, RPF and mixture-BMD approaches. Critically, its RPF worked example uses a hypothetical five-PFAS mixture with hypothetical values; it states that no conserved non-cancer mode of action has been identified across PFAS and that many PFAS are data-poor, and it flags NAM-based RPFs as a future possibility. So EPA has a framework and essentially no real RPFs.**
9. **NONE of the seven.**
**VERDICT: DEAD as an ML target; CRITICAL as a platform reference table. The 25-substance RPF list must be hard-coded from the Official Journal.** CONFIDENCE: VERIFIED on structure and on TFA's RPF; the full RPF table is UNVERIFIED.

### F3. Relative potency factors / toxicity equivalency for PFAS mixtures — generalised
Covered in F2. The standalone finding: **there is no open, substance-level, expert-accepted RPF table for PFAS beyond the ~25 in the new EU directive and the EFSA four. EPA's framework is methodological, with hypothetical worked numbers. RPF derivation requires a shared mode of action or conserved target plus similar dose-response shape, and EPA states no conserved non-cancer MoA has been identified.** This independently corroborates your "in vivo apical toxicity is not usable" conclusion from the regulatory side: **the regulators themselves cannot derive potency factors, which is strong external evidence that the structure–activity signal is not there to be found.** Property type: composite-or-categorical. ML: **NO.** VERDICT: DEAD. CONFIDENCE: VERIFIED.

---

## G. ANALYTICAL MEASURABILITY

### G1. AOF / EOF — total organofluorine measurability by structure
2. **EPA Method 1621 (adsorbable organic fluorine), aggregate organofluorine in aqueous samples via GAC adsorption then combustion ion chromatography. VERIFIED applicability limits from EPA's own FAQ (https://www.epa.gov/cwa-methods/frequent-questions-about-pfas-methods-npdes-permits): compounds with fewer than four carbons are poorly retained on the GAC, so recovery can be low; compounds with more than eight carbons may adsorb to sample bottles and tubing rather than the GAC; the worst-performing PFAS tested still exceeded 40 % recovery; typical sorbents retain PFAS of chain length C4–C10. It is less selective and has a higher detection limit than targeted methods, is subject to inorganic fluoride, chloride and DOC interference, does not identify which organofluorines are present, and is not applicable to non-aqueous matrices. Method 1633 targets 40 specific PFAS.**
3. **Both routes, and this is the screening criterion the brief rightly singles out: an alternative that cannot be measured cannot be monitored or enforced.** But the real finding is sharper and cuts the other way: **AOF's recovery window (C4–C10) is almost exactly the window of compounds that targeted methods already cover, and it systematically *misses* the short-chain and ultrashort species (TFA, PFPrA) that are the fastest-growing concern and the most likely alternatives.** So the "total fluorine catches everything" assumption is wrong for aqueous AOF. **Push-back on a common premise.** (Total fluorine by combustion/PIGE on solids does not share this limitation — see G4.)
4. **Matrix-dependent and two-body** (molecule × sorbent), with a clear molecular determinant: chain length / hydrophobicity controlling GAC retention — **the same physics as E1.**
5. **YES-WITH-CAVEATS, and this is an unexpected and rather elegant target: predict AOF recoverability from structure.** It is the same adsorption physics as GAC capacity, so a single sorption model serves both treatment removability and analytical recoverability. The caveat is data: per-compound AOF recovery values exist only in method-validation tables (EPA 1621 validation, and inter-laboratory studies), covering perhaps 20–40 compounds. **Low n, but the label is clean and the physics is shared with E1.**
6. EPA Method 1621 and its validation report (public domain, free). ALS/SGS/commercial technical notes (not primary). Nordic Council overview of PFAS analytical methods (https://pub.norden.org/temanord2024-510/2-overview-on-pfas-analytical-methods.html, free). **Per-compound recovery tables: REPORTED to exist in the 1621 validation; I did not open it. Compound count ~20–40, references ~2–5. This is a small, under-exploited, clean dataset.**
7. **Measured** (spike-recovery), with the *applicability boundary* being a method-level expert judgement.
8. No model. The incumbent is the method's own qualitative C4–C10 rule.
9. **logKow — DIRECT** (GAC retention). **logKaw — INDIRECT** (volatile losses are the >C8/short-chain failure mode in part). **A nice secondary point: his logKaw model is directly relevant to whether a compound is lost from an aqueous sample at all, which is a measurability determinant nobody has modelled.**
**VERDICT: PURSUE-IF the 1621 validation tables yield ≥25 per-compound recoveries — then "predicted analytical recoverability" is a differentiated, cheap platform feature with no competitor. Genuinely novel framing.** CONFIDENCE: VERIFIED on the method limits, REPORTED on the existence of per-compound recovery data.

### G2. Targeted LC-MS/MS amenability
2. Binary/ordinal: is the compound ionisable in negative-mode ESI, retained on a C18/HILIC column, and does a reference standard exist? Method 1633 covers **40** PFAS (VERIFIED).
3. Both routes. **Reference-standard availability is the binding constraint, not chemistry — and it is a commercial fact, not a molecular property.** For neutral/volatile fluorinated alternatives (HFOs, HFEs, fluorotelomer alcohols) LC-MS/MS is simply the wrong technique and GC is required.
4. **Composite-or-categorical.** Partly molecular (ionisability, retention), partly commercial (standard exists?).
5. **NO as stated, because the dominant term is standard availability.** The molecular sub-components (negative-ESI ionisability, retention time) are modelable and retention-time prediction for PFAS is a small active literature — but it solves a problem the field does not have.
6. Method 1633 (public domain, 40 analytes). Supplier catalogues for standards (commercial).
7. Mixed; **the "measurable" label is effectively regulatory-assigned** (what the method lists).
8. Retention-time prediction models exist (generic small-molecule, not PFAS-specific).
9. **logKow — INDIRECT** (reversed-phase retention). Others NONE.
**VERDICT: DEAD — the binding constraint is commercial, and a model cannot synthesise a reference standard.** CONFIDENCE: VERIFIED on the 40-analyte count.

### G3. TOP assay (total oxidisable precursor)
2. ΔPFAA (nmol/L) before vs after persulfate/heat oxidation; converts precursors to terminal PFCAs.
3. Both routes. **The criterion that matters for alternatives: a polyfluorinated alternative invisible to targeted analysis shows up in TOP, so TOP is the method that detects "hidden" precursors.** The counterpart finding is that **TOP does not oxidise perfluoroalkyl sulfonates and gives poor/variable conversion for several precursor classes, so it is neither complete nor quantitative per-compound.**
4. **Matrix-dependent / process-level.** The output is an aggregate, not a per-compound number.
5. **NO per-compound.** ΔPFAA is a sum; per-compound conversion yields are known for only a handful of precursor classes and vary with oxidant dose. The modelable version is the substructure precursor flag of E11.
6. No compiled open dataset; the literature is inter-laboratory comparison studies. **"None found."**
7. Measured in aggregate; **mixed-and-untagged** with respect to which precursors contributed.
8. None.
9. NONE of the seven.
**VERDICT: DEAD as a target; relevant as a platform caveat ("this alternative would be invisible to targeted analysis but visible to TOP").** CONFIDENCE: REPORTED.

### G4. PIGE / total fluorine on solids
2. Particle-induced gamma-ray emission: total F (µg/cm² or ppm), non-destructive, on articles/textiles/paper. Detects **all** fluorine regardless of speciation.
3. **Both routes, and it is the method behind the 50 ppm total-F enforcement threshold (B4) and behind most consumer-product PFAS findings.** The screening consequence: **it cannot distinguish a benign fluorinated alternative from PFOA, so from an enforcement standpoint partially fluorinated alternatives carry the same analytical signature as PFAS.** Overlaps the **consumer/surface-applications sibling** — flagged.
4. Process-level / matrix-dependent (an elemental measurement on an article).
5. **NO.** Total fluorine is stoichiometry — computable from a formula with zero error and zero insight. Nothing to model.
6. n/a (method, not dataset).
7. Measured.
8. None.
9. NONE.
**VERDICT: DEAD; important context for B4.** CONFIDENCE: REPORTED.

---

## H. GROUPING AND READ-ACROSS

### H1. Regulatory grouping of PFAS, and whether structure-based grouping is a modelable task
2. No threshold. Grouping schemes in use: the OECD/Buck terminology tree (PFCAs, PFSAs, PASF-based, fluorotelomers, PFPEs, side-chain fluorinated polymers, fluoropolymers); ECHA's class-wide approach under the restriction; EPA's category approach for TSCA; the EU/EFSA sum-based groupings; and the **OECD 2021 definitional split that your brief already quantified (592 of 827 ECOTOX fluorinated compounds meeting the definition, leaving 234 fluorinated non-PFAS).**
3. **Both routes, and grouping is the mechanism by which regulation actually scales.** The platform-relevant point: **the regulatory trend is away from per-substance assessment and toward class treatment, which reduces the marginal value of per-substance property prediction for *PFAS* while increasing it for *alternatives*, where the question is "is this thing in or out of the class, and which analogues can I read across from".**
4. **Composite-or-categorical** — a taxonomy, partly structural and partly historical/commercial.
5. **YES-WITH-CAVEATS, and this is a legitimate and under-rated target.** Structure-based grouping (clustering fluorinated chemical space on fingerprints + predicted properties, then checking cluster coherence against regulatory categories) is a well-posed unsupervised/semi-supervised task, and the labels for the supervised version are free because the OECD taxonomy is largely substructure-definable. **The honest caveat: most of the regulatory taxonomy is substructure-expressible, so SMARTS rules will beat a classifier on the defined classes. The value is in the *residual* — compounds that fall outside the named classes, which is exactly where novel alternatives live.** Secondary value: **a predicted-property-based grouping gives a defensible read-across neighbourhood, which is the single most useful thing a regulator or registrant wants and which his seven models are well suited to provide — read-across justification is a legitimate, standards-recognised use of QSPR output under REACH Annex XI.**
6. **CompTox PFAS lists (VERIFIED: PFASMASTER 12,039 retired; a PFASSTRUCT-family list at 14,735 structure-assigned DTXSIDs; plus PFASDEV for UVCBs, PFASMARKUSH, EPAPFASCAT, PFASOECD). OECD Global PFAS Database mirrored as PFASOECD. Licence: public domain / CC0 for DSSTox. Fluorinated count: all of them, by construction. Distinct references: not applicable — these are inventories, not measurement sets, and that distinction is the single most important caveat on this row.**
7. **Regulatory-assigned-by-expert-judgement for category membership; computed for structure-derived groupings.** The inventories' *structures* are curated (good provenance); the *categories* are judgement.
8. **OECD QSAR Toolbox** (profilers: structural alerts, mechanistic domains, ECOSAR class — descriptor basis is substructure profilers, not continuous descriptors); Toxtree (decision-tree structural alerts); AMBIT/ToxCast clustering. **None of these use computed quantum-chemical descriptors for PFAS grouping, which is the gap.**
9. **ALL SEVEN — INDIRECT but collectively DIRECT.** Grouping on a vector of seven predicted DFT-derived properties is a genuinely different and defensible grouping basis from fingerprint similarity, and it is the one application where the whole model suite is used at once rather than one model per endpoint. **This is the strongest "use all seven" story in my domain.**
**VERDICT: PURSUE — property-space grouping and read-across neighbourhood generation for fluorinated chemical space. Large free inventory, free structural labels, recognised regulatory use under REACH Annex XI, and it uses all seven models. The weakness is that it is a tool rather than a validated prediction, so it needs a credible evaluation design.** CONFIDENCE: VERIFIED on the inventories, UNCERTAIN on PFASSTRUCT version numbering.

---

# THREE MOST PROMISING

1. **log Koc for the PMT / vPvM mobility criterion (A3).** The criterion PFAS created, with an exact threshold (log Koc < 3 for M, < 2 for vM, lowest value pH 4–9 for ionisables), a continuous single-molecule component, essentially no open experimental data for fluorinated compounds (OPERA: 48 fluorinated / 7 references), a failing incumbent (KOCWIN), and a *computed* incumbent (COSMOtherm) that the regulatory community already accepts — which both supplies labels and legitimises a computed replacement. His logKow model is in the right thermodynamic family and his dipole model covers the electrostatic term KOCWIN ignores. The thing that must be stated on the tin: training on COSMOtherm labels builds a fast COSMOtherm emulator.

2. **Radiative efficiency, and through it GWP (C1–C2).** The only pure single-molecule physical target in my domain with >200 open values plus ~500 additional spectra and two independently curated sources (Hodnebrog 2013/2020 and the WMO Ozone Assessment appendices, all free). No expert judgement, no matrix, no partner, no ceiling effect, settled physics, honest provenance tagging, and **it is the criterion that actually drives substitution in the gas/refrigerant/electronics-gas sectors — more than PFAS status does.** None of his seven predicts RE, but his entire pipeline transfers, and dipole moment is one derivative away from IR intensity. The only cost is PDF table extraction. If he wants one new model that is defensible from first principles, this is it.

3. **Electrochemical (BDD) destruction rate constants (E8) — as a paper, not a product.** The only destruction technology with a published quantitative structure–activity correlation (removal vs logKow, r = 0.8), ~20–25 compounds across ~28 studies, and **two of his seven models are more mechanistically apt than the published incumbent descriptor**: oxidation potential is the correct quantity for direct anodic electron transfer and nobody has used it, with BDE covering the subsequent C–F cleavage. Small n, heterogeneous process conditions, needs a hand-built table. High scientific credibility per unit effort; no product.

Honourable mention, because it is the most *original* framing in the catalogue: **predicted analytical recoverability (G1)**. EPA's own method documentation gives the structural applicability window (C4–C10, >40 % worst-case recovery, short-chain lost on the sorbent, long-chain lost to tubing), it is the same adsorption physics as GAC capacity so one model serves two purposes, and "this alternative cannot be monitored" is a screening criterion with no competitor tool.

# THREE CLEAREST DEAD ENDS

1. **Supercritical water oxidation, plasma, HALT, sonolysis and incineration (E6, E7, E10) — chased as instructed, and the answer is a firm no.** Two independent killers that compound: labels are ceiling-censored (DREs routinely reported as >99.99 % for everything tested, so near-zero variance) and compound counts are order-of-ten at best, often measured in mixtures rather than singly, with each study using different reactors and conditions so the process dimension is untagged. The bitter part, which confirms your thermal finding rather than rescuing it: **BDE is mechanistically the best match in the entire catalogue for exactly these endpoints, and these are the endpoints with the least data.** Worth stating as a headline finding of the whole project, not a footnote. No per-compound SCWO table exists that I could find; I could not open two key reviews, so that negative is REPORTED rather than VERIFIED.

2. **Every composite regulatory classification as a direct ML target: PBT/vPvB, PMT/vPvM overall, GreenScreen Benchmark, MCLs, EQS and RPFs, polymer of low concern, essential use (A4, D1, B2, B3, F1, F2, F3).** These are decision rules and committee outputs, not properties. The federal MCL set now covers **two** molecules. EPA's own mixtures framework publishes RPFs only as hypothetical worked examples and states that no conserved non-cancer mode of action has been identified across PFAS. GreenScreen's evidence hierarchy explicitly ranks authoritative lists and expert judgement above estimated data, and forbids using the absence of a structural alert to assign Low hazard — so model output cannot move a PFAS score by construction. The right architecture throughout is: model the components, implement the published rule in code, and never train on the composite label.

3. **POCP (C4) — chased hard, as instructed, and the result is a clean negative worth having.** Total POCP values for fluorinated compounds that I could locate: **about ten**, from effectively one or two independent sources (UNEP EEAP 2022 Ch. 6 SI Table 3, resting on the Jenkin/Derwent MCM work). The labels are box-model outputs, not measurements, and the quantity is airshed-dependent (two values per molecule). Unmodelable for lack of data, and arguably unmodelable in principle since POCP is a trajectory-model result over an explicit mechanism. **But the ten values are worth hard-coding, because they contain a real screening insight: the saturated HFCs sit at POCP 0.01–0.7 while the HFOs that replaced them for GWP reasons sit at 0.98–7.32 — the low-GWP substitution created a photochemical-ozone and TFA problem.** That is the regrettable-substitution signature the platform exists to catch.

Also genuinely dead, and worth saying because it looks promising: **ODP**. It needs chlorine or bromine; current PFAS and their alternatives mostly have neither; a one-line rule on Cl/Br presence is exact. Everyone lists ODP and it does no work.

# FLAGGED FOR THE AUDITOR

**Verification debts I am handing back, in priority order:**
1. **`SCIHUB - Burkhardt_Polanyi.xlsx` (DOI 10.23719/1528436) was not opened — `pasteur.epa.gov` is refused by this session's proxy with HTTP 403.** The "428 PFAS" count is from the data.gov catalogue record, which I did read. **The decisive unknown is how many of the 428 are measured isotherms versus Polanyi extrapolations off a small anchor set. My strong prior is that the measured subset is small and the 428 is extrapolation — the dataset's own title says "estimated with Polanyi Potential Theory". If anyone downstream repeats "428-compound GAC dataset" without that qualifier, that is the silent-mixing error the brief warns about, originating in my section.**
2. **The Brusseau 2025 Water Research air–water interface meta-analysis gives 74 studies but does not state a PFAS compound count** on the publisher page, and the paper is paywalled. Table SI-1 is referenced; whether it is a per-compound machine-readable database is unknown. Also unresolved: your two foam-fractionation leads, 10.1039/d5ew00440c (RSC would not fetch, client error) and 10.1111/gwmr.70067, remain unpulled.
3. **The Directive (EU) 2026/805 per-substance RPF table is unverified by me** — I read a law-firm/consultancy summary, not the Official Journal Annex. Confirmed from that summary: sum of 25 PFAS as PFOA-equivalents for surface water, sum-of-20 for groundwater, 0.0044 µg/L for the sum of four, TFA at RPF 0.002. **The other 24 RPFs need pulling from the OJ.** The SCHEER opinion on the derivation and a Concawe critique both exist as free PDFs and are unread.
4. **CompTox PFAS list version numbering is UNCERTAIN.** I verified PFASMASTER = 12,039 (retired, last updated 10 Aug 2021) and a PFASSTRUCT-family page serving 14,735 structure-assigned DTXSIDs, but I could not reliably attach that second count to a specific version (V3/V4/V5), and the `dashboard-api` endpoint I tried returned empty. Someone with working dashboard access should pin the current PFASSTRUCT and PFASDEV counts.
5. **The "no curated list of substances assessed against PMT/vPvM criteria" claim is an absence claim** and absence is hard to establish. The CLP PMT/vPvM classes are new enough that harmonised classifications barely exist, which makes the claim plausible, but it deserves a second look. The Env Sci Eur PMT scoring paper (10.1186/s12302-023-00749-w) has an SI I did not open and may contain exactly such a list.
6. **I did not verify whether his BDE model emits C–H bond dissociation energies or only C–F.** The C3 atmospheric-lifetime recommendation (BDE → k(OH) via Evans–Polanyi, against a documented AOPWIN weakness on fluorinated C–H) rests entirely on it being C–H-capable. If it is C–F only, demote C3 from PURSUE-IF to WEAK.
7. **Pages that would not load, so my read on them is secondary:** `pmc.ncbi.nlm.nih.gov` served Google reCAPTCHA (cost me the PFAS destruction-technologies review PMC9778349 and the Polanyi paper PMC10208310); `nature.com`, `pubs.rsc.org` and ECHA's own PFAS Q&A document endpoint and `envirotech-online.com` all returned client errors; ResearchGate blocked the BDD structure-dependence paper.

**Sibling-domain seams, so the auditor can check both sides:**
- **Environmental fate / biodegradation agent:** degradation DT50 (A1), atmospheric lifetime and k(OH) (C3 — I claim it tentatively; they may own it), TFA and PFCA formation yields (C6), precursor transformation (E11). **C3 is the seam most likely to be either double-counted or dropped.**
- **Industrial / technical applications agent:** essential use and derogations (B2), and the functional-class prediction idea in D2 (replace-as-a-surfactant), which needs functional-property models he does not have.
- **Consumer / surface applications agent:** PIGE and total fluorine on articles (G4), and the 50 ppm total-F enforcement threshold (B4).

**Where I think a premise is wrong — four pushbacks, in descending confidence:**
1. **"Total organofluorine catches everything" is false for aqueous AOF.** EPA's own FAQ states that compounds below four carbons are poorly retained on the GAC and compounds above eight may be lost to bottles and tubing; the retention window is C4–C10. **So AOF systematically misses the ultrashort species (TFA, PFPrA) that are the fastest-growing concern and the most likely degradation products of alternatives.** Combustion/PIGE total fluorine on solids does not share this limitation, so the two must not be treated as the same capability.
2. **Designing an alternative to fall just outside the OECD/EU PFAS definition buys much less than it appears to.** The EU restriction's enforcement limit for total PFAS relies on **total fluorine at 50 ppm**, chosen because polymeric PFAS reference standards do not exist. Total fluorine cannot distinguish a benign fluorinated alternative from PFOA. **The operative screening boundary for alternatives is therefore closer to "contains fluorine at all" than to "meets the PFAS definition"** — which, combined with PMT/vPvM closing the short-chain route and TFA now carrying an RPF, means the fluorinated-alternative design space is narrower than the definitional carve-outs suggest.
3. **The most important classification in PFAS regulation is not an ML problem.** The OECD definition is a SMARTS query; the EU variant is a SMARTS query plus a CF3-X/X-CF2-X′ exclusion. Exact rules beat any model. The genuinely hard residue — UVCBs, polymers, Markush structures without definite SMILES — is unsolvable by *any* model, not merely by his. Similarly, total fluorine is stoichiometry, and ODP is a Cl/Br presence test.
4. **Regulatory inability to derive RPFs is positive evidence for your toxicity conclusion, not merely consistent with it.** EPA's 2024 mixtures framework states that no conserved non-cancer mode of action has been identified across PFAS and publishes RPFs only for a hypothetical five-PFAS example; the EU directive's 25 RPFs are committee read-across. When the regulators with the full non-public dataset cannot establish potency relationships, the inference that the structure–activity signal is absent is considerably stronger than "the open data are too sparse". **This is independent external corroboration of the in-vivo-toxicity dead end from a completely different direction, and it belongs in the final write-up as such.**

**One structural observation across my whole domain that I think should survive into the final catalogue.** The treatment technologies split cleanly into two families by mechanism, and **both have the same blind spot**: sorption and interfacial methods (GAC, IX, foam fractionation, plasma, and AOF sampling itself) all depend on hydrophobic or surface-active character and therefore all fail on short-chain, mobile, low-molar-volume species — while membranes fail on exactly the same species for size reasons. **Short-chain and ultrashort PFAS and TFA are simultaneously the species that PMT/vPvM targets, the species that AOF cannot recover, the species no treatment removes, and the species that the low-GWP alternative portfolio degrades into.** Four independent lines in my domain converge on one region of chemical space. **If the platform surfaces one composite flag, it should be "mobile, non-removable, hard-to-measure, and a likely degradation sink" — and the modelable inputs to that flag are log Koc, logKow and logKaw, two of which he already has.** That is the strongest single recommendation I can make, and it is a composition of existing models rather than a new one.

**Memory note:** nothing in the user's memory store bears on this task, and I used none of it. (The attached project is "post_doc"; project docs are not reachable from this session, so if a `claude artifact overview` doc constrains the catalogue's format, I have not seen it.)