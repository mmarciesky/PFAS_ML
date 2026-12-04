# REPLACEMENT-ROUTE HUNT — findings

Local check first: `/home/claude/opera/data_x/`, `/home/claude/dl_gluge/`, `/home/claude/opera/data_x/dl_gluge/` contain only incumbent-side property datasets (OPERA QR .sdf files, polymer/surfactant downloads). `dl_gluge` is **empty** in both locations — the Glüge workbook is not on disk here, so the 365/290/165/145 record weights were taken as given, not re-derived. Nothing local describes replacements. Everything below is web-sourced.

**Headline on counting (Rule 2), stated once because it governs every block: not one replacement class I found has a dataset with machine-readable structures.** There is no replacement-side analogue of OpenPoly or SurfPro. The largest enumerations I located are a certification registry of 81 foam products with zero composition data, and a 2026 ChemSec electronics report listing ~40 named commercial products, also with zero structures. So total-compound / nF>0 / PFAS-like-vs-lightly-fluorinated counting **cannot be reported for any replacement class**, because the populations do not exist as structure files. That absence is the single most consequential finding for a screening platform.

---

## 1. FIRE-FIGHTING FOAM (365 records)

**1a. Synthetic fluorine-free foam (SFFF / F3) — hydrocarbon + sugar-surfactant + polysaccharide-thickener systems**

- **Commercial, broadly.** The commercial landscape is now large and I can enumerate it: GreenScreen Certified lists **81 certified firefighting foam products, 80 Silver and 1 Gold**, across **14 suppliers** — Dafo Fomtec, Perimeter Solutions (Solberg / Phos-Chek / Auxquimia / Dwight's), Angus Fire, National Foam, Tyco Fire Products (Ansul / Chemguard / Skum / Thunderstorm), Sabo Foam, BIOEX, Eau et Feu, VanRullen-Uniser, Safeguard Fire Protection, Viking, Fogmaker, Enforcer One, Fire Suppression Innovations, Verde Environmental, Cross Plains Solutions. All certificates expire 2027-07-31. (https://www.greenscreenchemicals.org/certified/products/category/firefighting — VERIFIED, read the registry; it is a *certification* record, not a performance measurement.)
- **The brief's two named products are both in it, and so is a third generation**: Solberg RF3 (cert 20231022), Fomtec Enviro Force (20261014), Fomtec Enviro 3x3 NEO and Fomtec Norse 3x3 NEO (20261006/20261007) — the "NEO" and "Force" grades are later than RF3/Enviro and are not the concentrates the 26,320 / 16,120 cP viscosity figures were measured on. **Do not carry those viscosities forward onto the NEO/Force generation without re-measurement.**
- **Military qualification.** Perimeter Solutions' **SOLBERG 3% MIL-SPEC SFFF** was the **first fluorine-free concentrate added to the DoD Qualified Products List, announced 13 September 2023**, manufactured in Green Bay, Wisconsin, tied to MIL-PRF-32725 (released 12 January 2023). (Firehouse press release, VERIFIED via fetch — it is a **vendor press release**, not a Navy document.) The registry now also shows Phos-Chek 3% Mil-Spec SFFF, Solberg 3% Mil-Spec SFFF (ESP), BIOEX ECOPOL A3+ MILSPEC, National Foam AvioF3 Green Mil 3%, Fomtec Norse MIL and Foamtec Enviro MIL — i.e. **at least 7 mil-spec-grade F3 concentrates exist across 5 suppliers.**
- **Correction to a stated premise.** Perimeter states its MIL-SPEC SFFF **contains no siloxanes** and no intentionally added PFAS. The queue describes F3 as "siloxane and hydrocarbon surfactant systems"; the leading QPL product is explicitly siloxane-free. Siloxane-surfactant F3 exists as a class but is not what qualified first.
- **Route status: genuinely PFAS-free.** Not route-internal.
- **Structures: none.** Every one of the 81 products is trade-named only; the registry gives "no ingredient, hazard, or composition details." A screening platform cannot score any of them. Rule 6 flag, maximal.
- **Civil qualifications are visible in the product names, which is the only structured datum available**: ICAO-B (Ansul/Skum NFF-3B), ICAO-C (Angus Jetfoam ICAO-C 3%/6%, AirFoam OACI-C), UL 201 (four NFF 3x3 UL 201 grades). So ICAO Level B and C and UL 201 are both demonstrably attainable by F3.
- **Criterion asymmetry — UNRESOLVED, and I want to flag this as the single gap I could not close.** Whether **MIL-PRF-32725 removed the spreading-coefficient / film-formation clause** that MIL-PRF-24385 imposes is the exact question asked, and I could not read the spec. Four routes failed (URLs in the unreachable section). The FAA Part 139 CertAlert 23-07 (8–13 September 2023) names MIL-PRF-32725 as the new F3 standard but **explicitly does not compare the two specs and does not state the requirements** (VERIFIED by fetch). What the CertAlert *does* establish, and it is a real criterion asymmetry of a different kind: **F3 concentrates have no mixing compatibility with each other or with AFFF, must never be pre-mixed with water in vehicles or storage tanks, and "cannot be used as a premixed solution"** — a handling constraint AFFF never had, and one that is not a molecular property at all. Treat "MIL-PRF-32725 changed the acceptance criterion" as **UNCERTAIN**, not established.
- **Does it work? Mixed, and the honest answer is "not at mil-spec parity yet."** A *Chemosphere* 2026 review (Sector-specific PFAS-free alternatives, https://www.sciencedirect.com/science/article/pii/S004565352600158X) reports that F3 "full military-spec performance is not yet achieved" and that AFFF may still outperform some F3 systems, citing fire-test comparisons (Jahura 2024; Sudol 2023; IAR 2024). REPORTED, not verified at source.

**1b. Non-foam routes that escape the comparison entirely** — dry powders (NH₄H₂PO₄, ABC-MAP, Mg(OH)₂, NaHCO₃) and water mist with F500 additive, measured against lithium-ion, wood/ethanol and LPG fires (Tang 2023; Liu 2023; Ibrahim & Patruni 2020, via the *Chemosphere* 2026 review). REPORTED. These share **no number at all** with AFFF: there is no spreading coefficient, no surface tension, no expansion ratio for a dry powder. A molecular platform cannot place them.

---

## 2. PERSONAL CARE AND COSMETICS (290)

**Incumbent side is now precisely enumerated, which is worth having.** FDA's *Report on the Use of PFAS in Cosmetic Products* (published **December 2025**, listing data as of 30 August 2024) identifies **51 intentionally added PFAS across 1,744 cosmetic formulations**, the top three being **PTFE (490 products), perfluorononyl dimethicone (232), trifluoroacetyl tripeptide-2 (164)**, with functions spanning film forming, emulsion stabilising, viscosity control, antistatic, binding, surfactant and hair-dye acceleration. (https://fda.gov/media/190319/download — VERIFIED by fetch; a regulatory report built on product-listing submissions.)

**Replacement: essentially unnamed. This is a negative finding and it is the real answer for this category.**
- The FDA report names **exactly one** alternative — "cellulose-based raw material," in a single reformulation anecdote — and **names no alternative at all** for film formers, emulsifiers or texture modifiers. It makes **no statement** about wear time, transfer resistance or water resistance for either side.
- The *Chemosphere* 2026 review lists jojoba oil, shea butter, squalane, coconut alkanes, bio-based silicones, carnauba/candelilla/beeswax, PHA and modified starch, with **no supplier named for any of them and no measurements** — all literature review, plus two market-research sources. It concedes remaining "performance gaps" for "waterproof or long-lasting products."
- **Commercial / patented / hypothetical:** the ingredient classes are all commercial as commodities; **what does not exist is a documented substitution** of any of them for perfluorononyl dimethicone or PTFE in a long-wear foundation. Per Rule 1 there is no document that says it works.
- **Criterion asymmetry:** the incumbent is specified by INCI identity and a function word ("film forming"); the alternative is judged by panel-scored transfer resistance and wear time. **They share no number.** Rule 7 applies hard here: the molecular-level quantity that *would* be shared is the film's receding contact angle against sebum (a ~30 mJ/m² liquid) and its elastic modulus after solvent flash-off — neither is reported anywhere I found, for either side.
- **Route status:** the named alternatives leave fluorine entirely. **But note perfluorononyl dimethicone is a silicone-fluorocarbon hybrid, and "bio-based silicone" substitution for it is a within-silicone move that drops the fluoroalkyl graft — closer to route-internal in structure than the marketing implies.**
- **Structures: identifiable for once.** Squalane, carnauba wax constituents, beeswax esters, PDMS and modified starches are all structure-specifiable. This is one of the few categories where the alternative is *more* machine-readable than the incumbent (PTFE and "perfluorononyl dimethicone" are polymer-class names, not single structures).
- Confidence: **VERIFIED** for the FDA incumbent enumeration; **REPORTED/UNCERTAIN** for every alternative.

---

## 3. MEDICINAL UTENSILS (165)

**3a. Coatings and liners replacing PTFE/FEP/PFA**
- Named alternatives, all from the *Chemosphere* 2026 review: **PVP, PEG, poly(2-oxazoline), sulfobetaine and phosphobetaine zwitterions, medical polyurethanes, silicone elastomers, PET**, plus alginate/chitosan/cellulose hydrogels. **Hydromer (2025)** is the one named supplier, cited for coating adhesion and lubricity — **a vendor claim**. Structure classes are identifiable (PVP, PEG, PDMS, sulfobetaine are all specifiable monomers).
- **Commercial** for hydrophilic coatings (Biocoat, Hydromer, Surface Solutions Group, Zeus all market them); **development** for the zwitterion and poly(2-oxazoline) classes.
- **Route status: genuinely PFAS-free.**
- **Criterion asymmetry:** PTFE liners are selected on coefficient of friction and particulate shedding; hydrophilic coatings are selected on *wet* lubricity after a prescribed number of insertion cycles, which requires hydration and therefore does not exist as a property of the dry polymer. A platform scoring the SMILES of PVP cannot produce it.
- I could not reach the one dedicated article on this (Innovation News Network, server error) — see unreachable list.

**3b. The sub-use with no route at all — and I can now put a hard citation on it.**
*Ophthalmologica* **2026, 249(3):275–287** (Romano et al., online 20 Feb 2026, EURETINA consensus; https://karger.com/oph/article/249/3/275/945107) — **VERIFIED by fetch.** Compounds in clinical use: **perfluoro-n-octane (PFO), perfluorodecalin (PFD)** as perfluorocarbon liquids; **perfluorobutylpentane (F4H5), perfluorohexyloctane (F6H8)** as semifluorinated alkanes; **hexafluoroethane (C₂F₆), octafluoropropane (C₃F₈)** as gases; heavy silicone oils containing F6H8 and perfluorooctyl-5-methyl-hex-2-ene (RMN3).
- The panel **reached consensus that "there is no available alternative for PFD and PFO."** For heavy silicone oils and for the fluorinated gases, **no consensus could be reached** on whether any alternative matches. Air was judged to have insufficient evidence.
- EURETINA formally asked ECHA for an **exemption or time-unlimited derogation**, and states a ban would create unmet clinical need **even with a 12-year derogation.**
- A second-order criterion inversion worth recording: the panel warns that **banning C₂F₆/C₃F₈ would push use toward SF₆, which has a much higher GWP** — a replacement that is worse on the very axis the restriction serves.
- **These are single small molecules with unambiguous structures** — the one medical sub-use that is fully machine-readable, and the one where there is nothing to screen *against*.
- Note the consensus classes **conventional silicone oil and SF₆ as PFAS-free**, which matters for how a platform labels the incumbent set.
- Separately, Hakamie (2025) via the *Chemosphere* review: for PTFE, ePTFE, FEP and PFA, "currently no non-PFAS alternative fully matches these critical properties." REPORTED.

---

## 4. SEMICONDUCTOR (145)

**4a. Photoacid generators — and I am going to push back on the framing.**
Source: **SIA PAG Case Study, June 2023** (https://www.semiconductors.org/wp-content/uploads/2023/06/FINAL-PAG-Case-Study.pdf — VERIFIED by fetch; an industry-association technical case study, which is neither a measurement nor a vendor sheet but a compiled review with primary data in it).

The brief says non-PFAS PAGs "cannot reach the acid strength at all" and are therefore judged on resolution and LER instead. **The document does not support the first half.** What it says:
- **CN5 (pentacyanocyclopentadiene)** and CN4-C1 are **non-fluorinated superacids with pKa −20.2** on the 1,2-dichloroethane scale, described as the best non-PFAS 193 nm candidate. **Acid strength is reached and is reported as a number.** It fails elsewhere: ~50% higher exposure energy than TPS-PFBS, PEB 140 °C vs 120 °C, high absorbance at 248 nm — and a cyanide ion was found in rat stomachs on feeding.
- **C1 bis-sulfonamide and tris-sulfonylmethide anions meet or exceed PFBS acid strength with low diffusion.** They are **not PFAS under the US EPA definition but are under others** — a definitional, not a chemical, failure.
- The real criterion is **photospeed, an explicitly composite endpoint** (acid strength × diffusivity × quantum yield), and the four PAG parameters — acidity, diffusivity, solubility, absorbance — "cannot be optimized independently" (Merck/EMD, SEMI AZ Breakfast Forum keynote, K. Gorman).
- The document's own conclusion is conditional, not absolute: "**it may be chemically impossible** to create strong and stable acids with nonfluorinated substitutes," and none of the alternatives reviewed generate acids strong enough for 193 nm *as deployed*.

**So the correct statement of the asymmetry is sharper than the brief's and should replace it:** acid strength is measurable on both sides and non-fluorinated anions can reach superacid pKa. What the perfluoroalkyl anion uniquely delivers is **four properties at once** — superacid strength, near-optimal diffusivity, transparency at all optical wavelengths, and chemical inertness toward the catalyst. The alternative is then judged on photospeed, a composite that collapses three of those four into one number, so the incumbent's four independently-measurable properties and the alternative's one composite **do not map onto each other**. That is the asymmetry, and it is a *dimensionality* mismatch, not a missing measurement.

Named chemistries with data: camphorsulfonate (worked at 248 nm, "completely ineffective" at 193 nm), triflate (too diffusive and volatile, causes haze), arylsulfonates (too diffusive), thiophene sulfonates TPSTN/TPSTBNO (dose-to-size 22 and 28 mJ/cm² for 150 nm L/S vs 20 for TPS-PFBS, with top rounding/footing), pentafluorobenzenesulfonic and 4-nitrobenzenesulfonic acid at 248 nm, bis-sulfonyldiazomethane (the only non-onium non-PFAS class **actually in use**, and only at 248 nm). Historical: hexafluoroantimonate and hexafluoroarsenate — strong enough, abandoned on toxicity and wastewater grounds. Incumbent: **PFBS/nonaflate, "the workhorse," optical density 0.99 at 193 nm**, used in all 193 nm dry and immersion resists.
- **Commercial status: no.** "No commercially available substitutes for most of the formulations."
- **Structures: fully identifiable** — these are named small anions. This is the most screenable category in the whole queue.
- **Route status:** the C1 bis-sulfonamide / tris-sulfonylmethide and the C4 octafluorobutanesulfonate / trifluoromethoxyethanesulfonate options are **route-internal** (still fluorinated, degradation and toxicity unstudied). Only CN5/CN4-C1 and the arylsulfonates leave fluorine.

**4b. Whole resist platforms — now at demonstration, not product.**
- **Fujifilm world-first PFAS-free negative-type ArF immersion resist**, announced **15 July 2025** with imec (https://www.imec-int.com/en/press/fujifilm-develops-pfas-free1-negative-arf-immersion-resist — VERIFIED). Demonstrated at **28 nm-generation metal wiring** with "high yield and high throughput." **Development stage**: Fujifilm "aims to proceed with customer evaluations and target early commercialization." Critically, the release **does not say which component was reformulated** (PAG, surfactant or quencher) and **makes no statement about the replacement anion chemistry** — so this is a performance claim with no molecular content whatsoever. Its "PFAS-Free" footnote is defined against the **OECD 2021 terminology**, which matters because the SIA document's C1 anions are PFAS under some definitions and not others.
- Merck/EMD: "innovative PFAS-free PAGs based on organic sulfates," tested in **AZ 15nXT** (comparable photospeed and pattern profile) and **AZ 3DT-310M** (slightly slower, good profile), both passing fast-aging. **Development.** For **topcoats (TARC/Aquatar) Merck describes no PFAS-free alternative at all** — PFAS supplies the low refractive index that suppresses film interference. **Add TARC to the no-route list.**
- EUV rinse: PFAS-free rinse "close to our POR material," judged on resist swelling and pattern collapse. **Development.** imec (2025) reports 32 nm line/space and 36 nm contact hole against PFAS references and calls full replacement "technically feasible" but needing development; ESIA (2023) calls complete elimination in advanced lithography "difficult." REPORTED via the *Chemosphere* review.

**4c. Etch and chamber-clean gases**
- **HFO-1234ze(E) as a low-GWP SiO₂ etch gas** (IBM Research publication). **ROUTE-INTERNAL — flag it exactly as the brief instructs for the refrigerant case.** It replaces C₄F₈ on GWP, not on fluorine.
- **Diluted elemental F₂ for chamber clean as an NF₃ replacement** (MRS Online Proceedings feasibility study). **This one genuinely leaves the PFAS route** — F₂ is not an organofluorine compound. Identified but not read (Cambridge paywall); **UNCERTAIN**.
- PFAS-free etchant-solution surfactants: alternatives reported for the wet-etch surfactant, separate from the gases. REPORTED.

**4d. Two-phase immersion cooling fluids** — ChemSec 2026: **Blue Wolf Fluids** markets PFAS-free replacements for 3M Fluorinert and Novec with no deployment information; **ZutaCore** pledged a 2026 PFAS-free direct-on-chip solution with no further timing; Microsoft (2025) and TSMC are moving to **water/propylene glycol and deionised water** direct-to-silicon cooling, TSMC targeting 2027. The report says it found **no confirmed deployed alternative for two-phase immersion cooling.** Note the replacement here is *water* — the asymmetry is total: the incumbent is selected on boiling point, dielectric constant and inertness, the replacement changes the heat-transfer architecture so those properties stop being requirements.

---

## 5. COATINGS, PAINTS AND VARNISHES (115)

- **BYK has committed to stop supplying PFAS-containing additives by end of 2025** (multiple trade reports: Coatings World, PCI, SpecialChem, European Coatings — REPORTED; the BYK product page itself does not carry the date).
- Named PFAS-free surface additives, read off BYK's own page (https://www.byk.com/en/product/highlights/pfas-free-additive-solutions/surface-additives — VERIFIED): **BYK-333** (silicone-containing, solvent-free/solvent-borne/aqueous), **BYK-361 N** (**polyacrylate-based** — the only one with a stated chemistry class), **BYK-399** (silicone-free, for coil/can/industrial/automotive), **BYK-3455** (fluorine-free substrate wetting and levelling, aqueous and UV, specifically for cosolvent-free systems).
- **Commercial.** Supplier named, products named.
- **Rule 6 and Rule 7 both bite.** Three of the four products have **no stated chemistry class**, and the page gives **no figures in mN/m** — performance is given as the words "surface tension reduction," "excellent levelling," "anti-cratering." The incumbent fluorosurfactant is specified by the number it hits (dynamic surface tension at a given rate); the replacement is sold on adjectives. The molecular quantity that *would* be shared, and is published for neither, is **dynamic surface tension at matched mesh-element frequency** — static equilibrium surface tension will not discriminate here, because levelling is a dynamic-wetting phenomenon.
- Route status: genuinely PFAS-free (fluorine-free is claimed for BYK-3455 explicitly).
- **Which PFAS product each replaces: not stated for any of the four.** A direct Rule 1 failure on the vendor's part, and it means the "what it replaces, in what application" question is unanswerable from the primary source.
- Related: **3M fluorosurfactants FC-4430/4432/4434, stain-resist additives SRC-220/SRA-250/SRA-451 and Easy Clean Coating ECC-4000/ECC-7000** are the identified incumbents in sealants/adhesives and concrete sealers (Danish EPA 2024, https://www2.mst.dk/Udgiv/publications/2024/01/978-87-7038-527-5.pdf). The alternatives section for construction products was past the fetch truncation — **unread, see unreachable list.**

---

## 6. TEXTILES / FLOOR COVERING / LEATHER / APPAREL (98 + 85 + 66 + 26)

**6a. C6 fluorotelomer chemistry — ROUTE-INTERNAL, and the data confirms it is also performance-equivalent, which is why it dominates.**
Danish EPA LOUS survey (https://www2.mst.dk/Udgiv/publications/2015/05/978-87-93352-16-2.pdf — VERIFIED by fetch) reproduces **Rudolf Group's own comparison table**: oil repellency **C8 = "Good", C6 = "Alike", dendrimer = "No oil repellency."** So the C8→C6 move costs nothing on oil by the manufacturer's own account, and the move out of fluorine costs everything. Tag C6 as a chain-length substitution inside the fluorinated route; treating it as PFAS-free is the category error the brief warns about, and the data says it is also the *only* move that preserves the function.

**6b. Fluorine-free DWR — and this is the clearest Rule 8 case in the whole queue.**
Named commercial products, by chemistry class, all from the Danish EPA survey (VERIFIED):
- **Paraffin / hydrocarbon wax:** Schoeller **ecorepel** and **protec-FF**, Archroma **Arkophob FFR liq**, Huntsman **Phobotex APK / JVA / RCO / ZAN**, CHT/Bezema **zeroF**, Texchem **Texfin HTF**, LJ Specialities **Itoguard NFC**, Fjällräven **Greenland Wax**.
- **Silicone (PDMS / silane):** Huntsman **Phobotex Catalyst BC / SSR / WS Conc**, Bluestar **RHODORSIL TCS 7001**.
- **Dendrimer / hyperbranched:** Rudolf **Ruco-dry ECO / BIONIC-FINISH ECO**, Tanatex **Baygard WRC / WRS** ("3D molecules").
- **Polyurethane:** one product, composition undisclosed.
- **Polymer film laminates (PVC, PUR):** do give water, oil and dirt repellency — **but the fabric is not breathable**, so the survey set them aside. A real replacement that fails the unstated requirement.

**The finding: none of them repels oil.** The survey's conclusion is that "none of these agents provides efficient repellency against oil, alcohol and oil-based dirt." Paraffin: no oil repellency, plus weak laundering and dry-cleaning durability. Silicone: water yes, oil no. Dendrimer: no oil repellency. Archroma's own table marks non-fluorinated waxes, silicones, dendrimers, (meth)acrylates/urethanes and particles **"−" for oil and alcohol** while all fluorinated classes are "+". Schellenberger 2018, via the *Chemosphere* 2026 review, found non-PFAS DWRs "rapidly lost oil repellency." **BIONIC-FINISH ECO is widely promoted and it works for water and does not work for the oil sub-use.** Say so plainly.
- **Criterion asymmetry, confirmed as the brief states it and worth keeping:** AATCC TM 118 / ISO 14419 grade oil repellency against a ladder of hydrocarbon oils of decreasing surface tension, so a hydrocarbon-wax finish is asked to repel its own chemical class. Note the Danish survey **does not cite AATCC 118 or ISO 14419 by name and reports no numerical oil ratings at all** — the whole class comparison in the literature is qualitative (+/−, "Good"/"Alike"/"No"). Rule 7: the molecular quantity is the finish's critical surface tension of wetting, which must fall below ~21–23 mN/m to repel the lower rungs; an n-alkane wax surface sits at ~30 mN/m and cannot.
- **Structures: partly identifiable** — PDMS and specific silanes yes; "dendrimer" and "3D molecules" are undisclosed architectures, and the PU product's composition is undisclosed. Rule 6 flag on the dendrimer class specifically, which is the one most often cited as *the* C0 answer.
- Rudolf's own BIONIC-FINISH ECO page is **robots-blocked** (see unreachable).

**6c. C8→C6 performance mechanism (side-chain crystallinity) — NO DATASET, and I could not confirm the mechanism from a readable primary source either.**
- *Progress in Organic Coatings* **213:109948 (2026)**, Zhang et al., a comprehensive industry+academia review of fluorine-free water repellents (https://www.sciencedirect.com/science/article/abs/pii/S0300944026000044 — fetched, abstract/intro only): reviews polyacrylate, organosilicon, polyurethane and dendritic classes; design principle is replacing fluorocarbon chains with long-chain alkyl groups. It attributes fluorocarbon performance to C–F bond strength, low surface energy and fluorine's atomic radius shielding the backbone — and **does not discuss side-chain crystallinity, does not mention AATCC 22/118 or ISO 14419, gives no quantitative fluorine-free vs C6/C8 data, and does not explain the C6 difference.** Paywalled past the intro.
- The crystallinity literature exists (Langmuir 2022 surface reconstruction; *Progress in Organic Coatings* 2023 on side-chain structure and α-substitution; US 8,889,230 "Side chain fluorochemicals with crystallizable spacer groups"; US 5,641,844) but the one paper that would carry the CF₂-count threshold returned a client error. **The brief's claim that the mechanism is side-chain crystallinity with a C8 threshold is consistent with the patent titles I found but is NOT verified here.** Treat as UNCERTAIN pending a read of a primary source; "patents and single papers only, no dataset" is confirmed.

---

## 7. PAPER AND PACKAGING (84)

**Rule 8 pushback: the premise that PFAS-free barriers "score badly" on the kit test is wrong, and the correction matters because it changes which screening target is the right one.**

*Polymers* **18(22):2903 (2026)**, "Oleophobic PFAS-Free Food-Contact Coatings" (https://www.mdpi.com/2073-4360/18/22/2903 — VERIFIED by fetch) reports **TAPPI T 559 kit values for PFAS-free coatings that reach the ceiling**: starch/zein **Kit 12/12** (Cobb60 ≈ 4.81 g/m²), chitosan/zein bilayer **12/12** (Cobb60 ≈ 4.88), chitosan/CNC with ethyl cellulose top layer **12/12**, chitosan–montmorillonite **9/12**, PVA/CNF at 2.0 g/m² **Kit 7 → 9 with 3% CNF**. The kit test is **not** the barrier for these systems.

What the paper actually separates is two mechanisms, and this is the real asymmetry:
- **Non-wetting (Cassie–Baxter, surface-geometry-stabilised)**, which "is thermodynamically metastable" and requires **re-entrant geometry** to hold oil suspended;
- **Pore sealing (barrier/tortuosity)**, for which "re-entrant geometry is essential for the first mechanism, but is not a prerequisite for the second," and which "underpins most practical paper coatings."

And the key statement for a screening platform: **"low surface energy sets a chemical ceiling but does not guarantee oil repellency… for oils, low surface energy must be complemented by surface geometry."** So the molecular descriptor is insufficient *for the incumbent too* — fluorochemical kit performance is not purely a surface-energy effect either.
- **True fluorine-free oleophobicity is demonstrated only on model substrates**: Liu & Kim (2014) doubly re-entrant SiO₂ repelling perfluorinated solvents with no fluorochemistry; Hegner et al. (2023) fluorine-free superomniphobic roll-off for liquids down to **31 mJ/m²**. The review found **no documented aqueous, fluorine-free process that reliably forms re-entrant structures on paper.** That is a genuine no-route sub-finding: re-entrant oleophobicity on a porous cellulose web.
- **Commercial products, named and verified:** **Solenis TopScreen** oil-and-grease-resistant barrier coatings (water-based, positioned against PE film *and* PFAS but **not labelled PFAS-free**), TopScreen Water Repellent, TopScreen Biowax-based (vegetable-oil derived, paraffin-free, MOSH/MOAH-free), TopScreen Cupstock (claimed to match PE-laminated cupstock), **Contour℠ / ContourSM** for molded pulp — described as replacing "intentionally added PFAS," "not PFAS based," **added to the pulp slurry before wet molding at $150–300/ton**, with surface-applied versions "in varying stages of development." FDA/BfR/GB9685 compliance claimed. **Vendor web page and vendor marketing PDF, © 2021, no kit numbers, no polymer named** — Rule 1 tier: vendor claim, no measurement. (https://www.solenis.com/en/destination/sustainable-paper-packaging/ and https://marketplace.chemsec.org/api/file/attachment/1134 — both VERIFIED as read, claims REPORTED.) Also **Kuraray Europe** starch/plant-based coatings (secondary source, unclear type).
- **Structures: mixed.** The research chemistries are structure-specifiable at the monomer level (PVA, chitosan, alginate, zein, ethyl cellulose, AKD, carnauba constituents, PDMS-graft-chitosan, alkyltrichlorosilanes, SiO₂/PDMS). **The commercial products are not** — Solenis names no polymer for any TopScreen or Contour grade. So the screenable population and the commercial population are disjoint.
- **Route status: genuinely PFAS-free.**
- **One hard caveat on the whole category:** BEUC (2021), via the *Chemosphere* review, tested "green" food-contact items for organic fluorine and found **over half exceeding recommended values** — i.e. a material share of products marketed as PFAS-free alternatives were not. Never infer composition from the marketing (Rule 3), and here there is a measurement showing why.
- Glenn et al. (2021): PFAS "remains superior for extreme oil/water resistance and durability." REPORTED.

---

## 8. REFRIGERANTS / AIR CONDITIONING / AEROSOL PROPELLANTS (28 + 4 + 3)

- **HFO-1234yf, HFO-1234ze: ROUTE-INTERNAL.** Confirmed as the brief states. They substitute HFC-134a and R-410A on GWP while remaining fluorinated, and HFO-1234ze(E) additionally appears as an etch gas (§4c) — the same molecule doing route-internal duty in two different Glüge categories, which is worth noting as a cross-category tag the platform will need.
- **Genuinely non-fluorinated:** CO₂ (R-744), ammonia (R-717), propane (R-290), isobutane (R-600a), propylene (R-1270), dimethyl ether. All **commercial** at scale.
- Also route-internal and worth flagging because it is actively marketed as a "low-GWP solution": **HCFO-1233zd(E) (Honeywell Solstice LBA)** appears as a construction-sector blowing agent in the Danish EPA 2024 inventory alongside 3M **FA-188** — fluorinated, route-internal.
- **The flammability asymmetry: I did not independently re-verify the IEC 60079-20-1 / NFPA 497 / DIPPR counts** (327 with 16 fluorinated, 231 with zero, 870 with four). They were given as established and nothing I read contradicts them. What I can add from this round: the live acceptance criteria for the alternatives are **ASHRAE 34 flammability class (A2L vs A3) and EN 378 charge limits** — i.e. the alternatives are gated by a *classification plus a quantity limit*, not by a measured property the incumbent also has. An HFC has no charge limit because the question never arose. **They share no number.**
- **CO₂'s 31 °C critical temperature forcing transcritical operation** is correct and is a system-architecture criterion, not a molecular one — the design variable is gas-cooler approach temperature at ambient, which no HFC system ever had to evaluate. A molecular platform can predict Tc; it cannot predict whether a transcritical cycle is acceptable in Phoenix.
- **Structures: fully identifiable, trivially so.** This is the most screenable category in the queue, and the irony is that the deciding criteria (charge limit, cycle architecture) are the least molecular.
- Confidence: **REPORTED** for the refrigerant landscape (trade/encyclopedic sources, MDPI *Encyclopedia* 5(1):5); the route-internal/PFAS-free classification is structural and therefore certain.

---

## 9. ELECTROPLATING AND METAL FINISHING (46 + 65 + 19)

**The off-ladder problem, now VERIFIED verbatim from the regulation (https://www.ecfr.gov/current/title-40/chapter-I/subchapter-C/part-63/subpart-N/section-63.342).** This is the cleanest result of the round.

- The surface-tension option **exists only if "a chemical fume suppressant containing a wetting agent is used."** Limits: **40 dynes/cm by stalagmometer (2.8 × 10⁻³ lbf/ft), 33 dynes/cm by tensiometer (2.3 × 10⁻³ lbf/ft)**, at any time during tank operation. Available under §63.342(c)(1)(iii), (c)(2)(iii), (d)(3), and for decorative trivalent chromium tanks without a wetting agent via (e)(3).
- **Operators who do not use a wetting-agent suppressant comply by stack concentration instead**: **0.011 mg/dscm** total chromium (existing, large), **0.015** (existing, small), **0.006** (new) for open-surface and enclosed hard chromium; **0.007** (existing) and **0.006** (new) for decorative chromic acid and anodizing; enclosed tanks may alternatively meet mass-rate limits under §63.344(f).
- Permitted control devices in Table 1 are **composite mesh-pad (CMP), packed-bed scrubber, PBS/CMP combined, fibre-bed mist eliminator**, plus any unlisted APCD on Administrator approval. **HEPA is not a control option** — it appears only in Table 2 as a housekeeping surface-cleaning method. **Polyballs/plastic balls and mechanical blankets are not named in Table 1 at all**, so a mechanical blanket is not even an enumerated compliance route; it survives only as a means of hitting the mg/dscm number.
- **PFOS-based fume suppressants may not be added to these tanks after 21 September 2015** (§63.342(c)(1)(v), (c)(2)(viii), (d)(4), (e)(2)).
- **This is the category to cite when explaining what a molecular screening platform structurally cannot do.** A composite mesh pad has no SMILES, no CMC, no surface tension. It is a fully compliant, commercially deployed replacement for a PFOS fume suppressant that **escapes the chemical criterion by escaping chemistry** — the regulation hands it a different endpoint (mg/dscm at the stack) and never asks it for 40 dynes/cm. Any claim that a screening platform covers this use category is false by construction.
- **Decorative trivalent chromium with a wetting agent is a regulatory hole worth noting:** §63.342(e)(1) excludes those tanks from the work-practice and continuous-monitoring requirements and the section sets **no emission limit for them**, only recordkeeping and reporting.
- Trivalent chromium bath replacement for hexavalent: **commercial for decorative, contested for hard/functional chrome** — trade literature characterises it as "promising but not proven" (finishing.com) and the EU restriction coverage is narrower than reported (Magneto). **REPORTED / UNCERTAIN**; note this is a *chromium* substitution, orthogonal to the PFAS question, and the two are often conflated.

---

## 10. PLASTICS AND POLYMER PROCESSING (56 + 29 + 11 + 8)

- **Non-fluorinated polymerisation aids are commercial.** Documented by a **measurement, not a vendor claim**: a 2024 LC-HRMS study interrogated a commercially manufactured fluoropolymer dispersion made with a non-fluorinated polymerisation aid, by targeted and non-targeted analysis for fluorinated residuals (PubMed 39288502). **This is the highest-provenance datum in the category** — someone took a real commercial product made by the replacement route and looked for what was left. I did not read the result values; **UNCERTAIN on the outcome, VERIFIED that the product class exists commercially.**
- Patent landscape is deep and old: **US 2009/0221776** (polymerisation of fluoropolymers using non-fluorinated surfactants), **US 6,861,466**, **US 7,041,728**, **US 7,101,925**, **US 7,612,139** (core/shell with low fluorosurfactant), **EP 3243851**. **Patented, with examples** — a meaningful tier above hypothetical.
- Incumbent processing aids named in the Danish EPA 2024 inventory: **Dynamar and Dyneon PA (3M), Fluon, Zonyl (Chemours), Kynar Flex PPA, Daikin PPA DA, Fluorolink (Solvay), Viton.**
- **The criterion asymmetry as stated in the brief is sound and I found nothing contradicting it, but I also found no document that states it.** It is a mechanistic inference — the fluorinated emulsifier is chosen because C–F does not chain-transfer, so a hydrocarbon alternative must meet dispersion stability and CMC *plus* an abstractability criterion the incumbent never faced. **Record it as a well-motivated hypothesis, not a sourced finding.** The patent examples would be where to verify it: they will report molecular weight and gel content, which is exactly the chain-transfer tell.
- **Route status:** non-fluorinated polymerisation aid replacing PFOA/GenX-HFPO-DA/ADONA is **genuinely PFAS-free at the surfactant** — but the *product* remains a fluoropolymer. This is a third category beyond "route-internal" and "PFAS-free," and the platform needs it: **PFAS-free auxiliary, fluorinated product.** Tagging these as PFAS-free replacements without that qualifier would misrepresent them as badly as calling C6 PFAS-free.
- **Structures: identifiable for the patent-example surfactants** (they are named hydrocarbon surfactants in the examples); **not identifiable for the commercial product**, whose aid is undisclosed.
- Context: OECD *Synthesis Report on Understanding Fluoropolymers and Their Life Cycle* (November 2025) exists and is the authoritative overview; **not read** (robots-disallowed on the PFPE companion, not attempted for this one).

---

## 11. ELECTRONICS AND WIRE

Source: **ChemSec, *Seek and You Shall Find: Alternatives to PFAS in Electronics*, 26 October 2026**, researched with **Fraunhofer IZM** (https://chemsec.org/reports/seek-and-you-shall-find-alternatives-to-pfas-in-electronics/ — VERIFIED by fetch). This is an NGO report compiling **company statements and vendor claims**, with Fraunhofer technical support. Treat the product existence as reliable, the performance claims as vendor-tier.

**Wire, cable, connector insulation replacing FEP/PFA — commercial, named:**
- **Igus chainflex** cables, most PFAS-free, using **PVC, polyurethane, TPE** — with **slightly lower maximum temperature and chemical resistance** than the fluoropolymer options, stated.
- **Allectra**: **polyimide-insulated wire with no PTFE bonding layer**, and **PEEK-based in-vacuum coaxial and triaxial connectors**, commercially available and in use at research facilities. **Higher-frequency versions remain in early R&D** — the limit is explicit.
- **Habia**: fluoropolymers replaced with polyesters, PEEK, polyethylene and halogen-free compounds in many applications.
- **BASF Ultrason (PPSU)**, marketed from October 2026 — **but note Ultrason KR 4113 contains PTFE**, a trap for anyone reading the brand as PFAS-free.
- Generic set: PVC, XLPE, XLPO, TPU, HDPE, silicone, PEEK, PMP, polyimide. **Stated limits: PMP is brittle at room temperature; XLPE dissipation losses rise above 1 MHz.**
- **Structures: identifiable at the repeat-unit level** for all of these. One of the better-screenable classes, with Tg and gas-transport analogues already in the incumbent datasets.
- **Criterion asymmetry as the brief frames it (NFPA 262 / UL 910 written when FEP was effectively the only compliant jacket; FEP passes by halogen flame-quenching, an alternative must pass by char formation): I found no document addressing this.** It is unverified. The adjacent datum I did find is the **anti-drip** case below, which is the same mechanism argument in a different test.
- **Anti-drip agents in plastic housings — the sharpest "promoted but limited" finding here.** **LG Chem LUPOY ER5001PN** (PFAS-free FR PC/ABS, 2024, expanded 2026), **Trinseo EMERGE 8600PR** (Asia April 2024, Europe autumn 2026), **Sabic** PC-siloxane copolymer, **Mitsubishi XANTAR XF** (2023, parts to 0.6 mm), **Marshall** silica-based anti-drip ABS and PC in shipping product. **But: Trinseo says there is still no PTFE-free option for lower-molecular-weight polycarbonate flame retardancy, and Covestro's NIA-PFAS grades need more additive, which limits performance, so Covestro keeps PTFE as its anti-drip agent.** A vendor saying it cannot drop PTFE is the most credible negative evidence available.
- **PCB laminates — commercial and verified by supplier confirmation:** **Rogers RO4000 series incl. RO4830 Plus** (March 2025), confirmed PFAS-free across the range; **Isola Astra MT77** and **Tachyon 200JV** (production 2025); **ACCM Celeritas** (announced January 2025, availability unconfirmed).
- **Components:** onsemi (Jan 2023 statement), Knowles capacitors (Nov 2025 compliance statement), Taiyo Yuden (hundreds of inductors reformulated; April 2025 ferrite power inductor base-resin change).
- **Conformal coatings and passivation:** **actnano Advanced nanoGUARD** — the company claims it can replace PFAS coatings in **all but a small number of aerospace and medical applications**; **Nordic Semiconductor** switched a flagship SoC to a **Fujifilm polyimide passivation** in 2024 with quality and reliability unaffected (a device-maker statement, stronger than a coating vendor's); **HD Microsystems HD4100GT** developmental; **Plasmalex PlasmaGuard** claims 100% PFAS-free with **no independent test data**; **P2i** claims PFAS-free barrier coatings but **uses fluoropolymers in some products** — Rule 3, do not infer.
- **Vent and acoustic membranes replacing ePTFE:** **SAATI SAATIvent** (commercial), **SABEU TRAKETCH** (chemical resistance must be evaluated case by case).
- The report's overall conclusion, which is a defensible push-back on the whole premise of scarcity: for most electronics uses substitution is **"not primarily a technical problem" but a knowledge problem** — the alternatives exist and are not known to the people specifying. It still concedes a possible case for PFAS in **ultra-high-temperature, ultra-high-frequency, and some aerospace and medical** uses.

---

## 12. GLASS — ANTI-FINGERPRINT AND EASY-CLEAN (42)

**This category moved recently and the answer is now "commercial," which I did not expect.**
- **Henkel Loctite AF 8810 and AF 8812**, launched **14 April 2026**, explicitly "formulated without PFAS or fluorine ingredients," built on **silicone-based low-surface-energy technology**. AF 8810 for plastic display cover lenses, AF 8812 for glass (9H). Reported numbers: **5,000 eraser abrasion cycles with consistent water contact angles**, retained hydrophobicity after prolonged UV, cure in as little as 30 minutes with heat, compatible with spray and PVD mass production. (https://www.henkel.com/press-and-media/press-releases-and-kits/2026-04-14-... — VERIFIED by fetch; **a vendor press release**. No oleophobicity values, no absolute contact angles, no steel-wool data — and for an anti-fingerprint coating the absent number is the oleophobic one.)
- ChemSec 2026 adds: **CCM 7675 Duo Glass-Metal** in commercial EU use on displays and touchscreens; an **unnamed polysiloxane-based coating in high-volume production with slightly lower oleophobicity than fluoropolymers** — the quantified concession; **Kriya Materials** inorganic-organic nanocomposite already in market electronics and being validated for AR/VR waveguides; **Nanize** polysilazane in testing; **Daken Chemicals** silane coupling agent, commercial use unknown.
- Patents: **US 2015/0090026 / US 9,206,322** (non-fluorinated AF materials **and an evaluation method**, which is itself the Rule 7 point — a new criterion had to be invented), **WO 2024/206607**.
- **Route status: genuinely PFAS-free** (replacing perfluoropolyether-silane AF coatings).
- **Structures: polysiloxane and polysilazane are identifiable classes; the commercial Loctite and CCM products are trade-named only.**
- **Criterion asymmetry:** the incumbent PFPE-silane is specified on oleophobic contact angle (hexadecane) retained over abrasion cycles. The replacements are reported on **water** contact angle over abrasion cycles. **They share the abrasion count and not the liquid** — and the liquid is the whole point of an anti-fingerprint coating, since sebum is not water. Both Henkel's release and the ChemSec entry concede or omit oleophobicity. **Promoted and genuinely useful, but the main sub-use — resisting sebum — is where the data is missing.**

---

## 13. LUBRICANTS (20)

Source: Danish EPA, *PFAS and fluorine-free alternatives in lubricants and construction products*, **January 2024** (https://www2.mst.dk/Udgiv/publications/2024/01/978-87-7038-527-5.pdf — VERIFIED by fetch). Its alternatives content is **stakeholder-reported industry claims**, which the document itself flags as unverified — Rule 1 tier: neither measurement nor vendor datasheet but consultation response.

- **Incumbents named:** PFPE base oils **Krytox (Chemours), Fomblin Y and Z (Solvay Solexis), Demnum (Daikin)**; micro-powder PTFE (**Dyneon (3M), Fluon**); PCTFE base oils; fluorosilicone oils.
- **Alternatives named:** solid additives **graphite, amorphous silica, MoS₂, boron nitride, layered zinc phosphates**; R&D 2D materials **black phosphorus, WS₂, modified graphene** (with the useful note that **fluorinated graphene would itself be a PFAS**); **silicone oils and greases**, service ~−70 to 200 °C, "the closest base-oil alternative to PFPE"; **esters**; **ionic lubricants**; **polyurea-thickened silicone oil** (Chemie-Technik GmbH, one brewery application); water-based phenolic-melamine lacquer (Lubrizol, R&D).
- **Stakeholders say there is "currently no alternative" to PFPE base oil.** The required property set: low vapour pressure, oxygen and chemical resistance, non-flammability, inertness, radiation resistance, service to ~−80 °C. Silicone oil is explicitly "not a proper PFPE substitute, especially under harsh conditions."
- **Quantified penalties, all industry-reported:** PTFE friction reduction "cannot be matched" by BN, graphite or MoS₂, whose performance is humidity-dependent; BN performs below PTFE and **costs ~3× more**; premium esters may need **15–25× the lubricant volume** because of more frequent relubrication; a ban could increase wear **up to tenfold** in some applications. MoS₂ suits high load but not sliding/rotating duty.
- **A compatibility blocker that is not a performance criterion at all:** stakeholders say inorganic solids (graphite, MoS₂) are **incompatible with PFPE base oils**, causing lubricant loss — so the solid-additive route cannot be adopted incrementally inside an existing PFPE formulation. All-or-nothing substitution.
- **Also no alternative: PFAS-based solvents and cleaners for cleaning energised equipment that cannot be shut down.** Add to the no-route list.
- **The brief's asymmetry — a PFPE is never judged on oxidation induction time because it does not oxidise, while every alternative is — is consistent with the property list above ("oxygen resistance" is given as a PFPE selection criterion rather than a measured induction time), but the document does not state it.** Unverified; well-supported inference.
- **Structures: PAO, esters, PDMS, MoS₂, BN, graphite all identifiable. Krytox/Fomblin/Demnum are polymer-distribution trade names, not single structures** — so here the *incumbent* is the unscreenable side.

---

## 14. SPORT ARTICLE (82) — ski wax

**Thin.** The FIS fluorinated-wax ban is live and was repeatedly postponed before enforcement (FIS official update 2021-22; SnowBrains coverage of further postponement; *Ski Racing Media* "Future without fluoros" and "The Fluorine-Free Race Wax Development Process"; Swix/Toko/Holmenkol temperature charts for 2026/27). I did not fetch any of these — **REPORTED / UNCERTAIN throughout.** What the search surface confirms is the brief's point structurally: the fluorine-free race-wax product literature is organised **entirely by snow-temperature range**, i.e. by the wax's melt range, not by any repellency figure. **There is no shared number with a fluorinated wax**; the fluoro wax was selected on water/dirt repellency at the ski base and the hydrocarbon wax is selected on hardness matched to snow crystal temperature. **Structures: hydrocarbon waxes are specifiable as alkane distributions; commercial race waxes are trade-named with undisclosed additive packages.** Flag for a dedicated pass if this category matters.

---

# WHERE NO REPLACEMENT EXISTS AT ALL

Ordered by strength of evidence.

1. **Perfluorocarbon liquids for retinal endotamponade — PFD and PFO.** Formal expert consensus, *Ophthalmologica* 2026: "there is no available alternative." For heavy silicone oils and for C₂F₆/C₃F₈, **no consensus could be reached** that an alternative exists. EURETINA sought a time-unlimited derogation and says a 12-year derogation still leaves unmet clinical need. **Strongest no-route finding in the project.** (Blood substitution, liquid ventilation and organ perfusion were not separately verified this round; the endotamponade case is the one with a citable consensus.)
2. **Photoresist topcoats / TARC (Aquatar).** Merck/EMD's own roadmap describes **no PFAS-free alternative**, because PFAS supplies the low refractive index that suppresses film interference. A vendor saying it has no candidate is strong.
3. **193 nm immersion PAGs as a drop-in.** "No commercially available substitutes for most of the formulations"; "it may be chemically impossible to create strong and stable acids with nonfluorinated substitutes"; "some applications may have no solution." Qualified, not absolute — CN5 reaches the pKa, and Fujifilm's 28 nm demonstration shows the system-level problem is not closed either way.
4. **PFPE base oil.** Industry stakeholders: "currently no alternative." Silicone oil explicitly not a substitute under harsh conditions.
5. **PFAS solvents/cleaners for energised equipment that cannot be shut down.** Stakeholder statement, no candidate offered.
6. **Medical fluoropolymers PTFE/ePTFE/FEP/PFA as a class** — "currently no non-PFAS alternative fully matches these critical properties" (Hakamie 2025, via review). REPORTED.
7. **Low-molecular-weight polycarbonate flame retardancy without PTFE** — Trinseo, a supplier that makes a PFAS-free grade for the higher-MW case and says the low-MW case has no option.
8. **Re-entrant fluorine-free oleophobicity on porous paper.** No documented aqueous process exists; demonstrated only on model SiO₂.
9. **Two-phase immersion cooling fluids.** ChemSec found no confirmed deployed alternative — though it judges the derogation unnecessary, and the industry is routing around the problem with water-based direct-to-silicon cooling rather than substituting the fluid.
10. **Oil repellency in textiles by any fluorine-free route.** Not "no replacement for the finish" — a replacement exists and is commercial — but **no replacement for the oil-repellency function.** See below.

# PROMOTED BUT DOES NOT WORK IN THE MAIN SUB-USE

- **BIONIC-FINISH ECO and the whole dendrimer/silicone/paraffin DWR class.** Water repellency: works, commercial, many suppliers. **Oil repellency: zero.** Rudolf's own table says "no oil repellency"; Archroma's own table marks every non-fluorinated class "−" for oil and alcohol; the Danish EPA concludes none provides efficient repellency against oil, alcohol or oil-based dirt; Schellenberger 2018 found non-PFAS DWRs rapidly lost it. If the application is outerwear shell fabric judged on water, these are real replacements. If it is the oil-and-stain sub-use, they are not replacements at all.
- **Paraffin/hydrocarbon waxes additionally fail durability** — weak laundering and dry-cleaning resistance, independent of the oil problem.
- **PVC/PUR film laminates** do deliver water, oil and dirt repellency — and are **not breathable**, so they fail a requirement that appears in no repellency standard.
- **Non-fluorinated anti-fingerprint coatings**: commercial and shipping, with **"slightly lower oleophobicity than fluoropolymers"** stated by a high-volume supplier, and oleophobicity numbers absent from Henkel's launch release. Works for the touch-feel and water-beading sub-uses; the sebum sub-use is undocumented.
- **CN5 / pentacyanocyclopentadiene PAG**: reaches superacid pKa, and then needs 50% more dose, a 20 °C higher PEB, absorbs at 248 nm, and released cyanide in a rat feeding study. Repeatedly cited as *the* non-PFAS superacid; not a candidate.
- **"PFAS-free" branding that is not.** BEUC tested green food-contact items and found **over half exceeding recommended organic-fluorine values**. **BASF Ultrason KR 4113 contains PTFE** within a line marketed for PFAS-free electronics. **P2i** claims PFAS-free barrier coatings and uses fluoropolymers in some products. **Covestro** NIA-PFAS grades exist and Covestro still uses PTFE. Rule 3 is not a formality in this field.
- **C6 fluorotelomer chemistry**, if anyone presents it as an alternative. It is the incumbent route at a shorter chain length, and by the manufacturer's own table it is the only option that preserves oil repellency — which is precisely why it is not an exit.

# REPLACEMENTS THAT ESCAPE MOLECULAR SCREENING ENTIRELY

Listed because each is a real, deployed replacement that a SMILES-input platform cannot score, even in principle.

1. **Composite mesh pads, packed-bed scrubbers, fibre-bed mist eliminators, mechanical blankets and polyballs** replacing PFOS fume suppressants in chrome plating. Verified from 40 CFR 63.342: no surface-tension criterion applies to them; they are judged on **0.006–0.015 mg/dscm stack concentration**. No molecule involved.
2. **Dry powders and water mist** replacing AFFF. No spreading coefficient, no surface tension, no expansion ratio exists for a powder.
3. **Direct-to-silicon microfluidic cooling with water/propylene glycol or deionised water** (Microsoft 2025, TSMC targeting 2027) replacing two-phase fluorinated immersion fluids. The replacement is an architecture; the fluid's properties stop being the binding constraint.
4. **CO₂ transcritical cycle design.** Tc = 31 °C is predictable from structure; whether a transcritical gas cooler is acceptable at a given ambient is not a molecular question.
5. **F3 handling constraints** — no mixing between concentrates, no pre-mix with water, no premixed solution in vehicles. A real, FAA-documented barrier to substitution with no molecular representation.
6. **ASHRAE 34 class plus EN 378 charge limits** for hydrocarbon and ammonia refrigerants. The gate is a permitted *quantity* in a given occupancy, not a property.
7. **Surfactant-free aqueous polymerisation**, where it is used, replaces the emulsifier with a process. Nothing to score.
8. **The invented criterion itself**: US 9,206,322 claims non-fluorinated anti-fingerprint materials **and an evaluation method for them** — the replacement arrived with its own new endpoint, because the incumbent's endpoint did not transfer.

# WHAT I COULD NOT REACH — exact URLs

**MIL-PRF-32725 spec text (the spreading-coefficient question, unresolved):**
- https://www.acq.osd.mil/eie/eer/ecc/pfas/docs/news/MIL-PRF-32725.pdf — ROBOTS_UNREACHABLE
- https://media.defense.gov/2023/Jan/12/2003144157/-1/-1/1/MILITARY-SPECIFICATION-FOR-FIRE-EXTINGUISHING-AGENT-FLUORINE-FREE-FOAM-F3-LIQUID-CONCENTRATE-FOR-LAND-BASED-FRESH-WATER-APPLICATIONS.PDF — client_error
- https://www.acq.osd.mil/eie/eer/ecc/pfas/docs/news/F3-MILITARY-SPECIFICATION-FAQs.pdf — ROBOTS_UNREACHABLE
- https://www.acq.osd.mil/eie/eer/ecc/pfas/docs/reports/RTC-on-AFFF-Replacement-Progress.pdf — ROBOTS_UNREACHABLE
- https://quicksearch.dla.mil/Transient/A2B690DA9BAB4FC28F8BF2D4968D9D70.pdf — client_error (transient DLA URL, will need re-issuing from quicksearch.dla.mil)

**F3 measured physical properties (would settle the viscosity/spreading-coefficient generation question):**
- https://pubs.acs.org/doi/10.1021/acsomega.4c03673 and .../acsomega.4c03673 PDF — client_error on both WebFetch and curl
- https://apps.dtic.mil/sti/trecms/pdf/AD1172169.pdf — client_error (AFCEC/NRL evaluation of chemical and physical properties, likely the source of the cP figures)
- https://apps.dtic.mil/sti/pdfs/AD1111148.pdf — not attempted
- SERDP/ESTCP projects, not attempted: "Fluorine-Free Military Specification Development" and "Validation Testing of the Leading Commercially Available Fluorine-Free Foams" at serdp-estcp.mil — **these two are the highest-value unread items in the whole round.**

**Other:**
- https://www.rudolf-group.it/en/technology/bionic-finish-eco/ and https://www.rudolf.de/en/technology/bionic-finishr.html — ROBOTS_UNREACHABLE (Bionic-Finish ECO structure class unconfirmed from the vendor)
- https://www.sciencedirect.com/science/article/abs/pii/S0300944023002011 — client_error (the side-chain crystallinity / α-substitution paper; the CF₂-count threshold is in here)
- https://www.oecd.org/content/dam/oecd/en/publications/reports/2024/09/synthesis-report-on-understanding-perfluoropolyethers-pfpes-and-their-life-cycle_85823b60/99ee2d3e-en.pdf — robots_disallowed
- https://downloads.regulations.gov/EPA-HQ-OAR-2010-0600-0684/attachment_1.pdf — client_error (EPA's own "Development of Revised Surface Tension Limits"; eCFR covered the need)
- https://www.innovationnewsnetwork.com/rethinking-ptfe-a-pfas-free-path-forward-for-catheter-manufacturers/71379/ — SERVER_ERROR
- https://www2.mst.dk/Udgiv/publications/2024/01/978-87-7038-527-5.pdf — read to 100,000 of 370,327 chars; **the construction-products alternatives section (2.2.3) and the silane/siloxane concrete impregnants are past the cut.** Re-fetch at offset 100000.
- https://www.sciencedirect.com/science/article/pii/S004565352600158X (*Chemosphere* 2026 sector review) — read to 100,000 of 214,197 chars. Second half unread.
- https://www2.mst.dk/Udgiv/publications/2015/05/978-87-93352-16-2.pdf — read to 100,000 of 218,575; dendrimer/PU/"Other" sections truncated mid-way.
- https://www.mdpi.com/2073-4360/18/22/2903 — read to 100,000 of 171,625.
- OECD *Synthesis Report on Understanding Fluoropolymers and Their Life Cycle*, November 2025 — identified, not attempted.
- Curl/Bash is not a workaround: outbound requests to non-allowlisted hosts are refused by the egress proxy (govinfo.gov returned connect_rejected 403). Everything above must go through WebFetch or be allowlisted in claude.ai Settings → Capabilities.

**Not covered this round, for budget:** sealants and adhesives (46) beyond the 3M incumbent list, cleaning compositions (95), printing inks (110), building and construction (62) silane/siloxane impregnants and sol-gel, wood processing (24), floor covering and leather as distinct from apparel. Printing inks at 110 records is the largest untouched category and should lead the next pass.

**Memory note:** nothing in the user's memory store bears on this task and I drew on none of it. I read no memory files. The PFAS-platform memory entries listed in the snapshot (`pfas-screening-platform`, `bde-ml-model`, `dft-partition-benchmarking`, `pfas-descriptors-paper`) are described as covering Nate's own models and paper, not replacement chemistry, and per Rule 0 I did not touch the feature question in any case. Two items from this round are worth saving if the main session wants them, both learned from the web and not from memory: that the MIL-PRF-32725 spreading-coefficient question remains open with five dead URLs, and that no replacement class anywhere in the 62 categories has a machine-readable structure dataset.