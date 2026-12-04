# Round 2 — Replacement structures from the patent literature. Premise refuted.

Agent report, 2026-11-25. **The platform's biggest stated limitation — "it can score
incumbents and not alternatives" — is no longer true for 8 of 10 classes.**

The core claim under test was: *no PFAS replacement class has machine-readable structures
anywhere* (81 GreenScreen foam products, ~40 electronics products, CARB/SCAQMD approval
lists, all structureless). **That claim is false.** The patent literature carries explicit
Markush formulae, named specific compounds, and in three cases CAS numbers — because a
patent must enable the invention, while a product datasheet need not.

All fluorine counts are RDKit `[#9]` substructure matches on SMILES written from the
patents' own chemical names. No regex. **Every number from a patent example is a measured
value reported by an interested party with no independent replication.**

---

## R1 — Fluorine-free firefighting foam · VERIFIED · two independent patent families

**Family A — US10780305B2, "Organosiloxane compounds as active ingredients in fluorine
free fire suppression foams", Tyco Fire Products LP, priority 2016-03-18.** The best
structural source in the sweep.

Enumerable Markush (Formula I): siloxane head `R1–R4 = CnH2n+1, n=1–3` (methyl preferred);
linker `B = S, O, or N(R5)` with `R5 = H or CqH2q+1, q=1–3` (N-methyl preferred); spacer
`L = C1–C6 alkylene` (narrowed C2–C6), `C5–C6 cycloalkylene, or benzyl`; ionic head
`X = –CO2M, –SO3M, or –NH4T`, `M = Na+/K+/H`, `T = Cl–/Br–/I–`. Target HLB ~0–20, with
embodiment windows 3–6, 7–9, 12–16, 15–18. **A fully enumerable space, not one compound.**

Three exemplified structures: **S1** (methyl siloxane, N-methyl linker, C2 spacer,
sulfonate Na) · **S2** (sulfur linker, C2 spacer, carboxylate Na — *the patent's own
synthesis example is internally inconsistent with its drawn structure*) · **S3** (oxygen
linker, benzyl spacer, sulfonate Na).

Precursors with CAS: **(3-glycidoxypropyl)-bis(trimethylsiloxy)methylsilane CAS 7422-52-8**
(Gelest) · **poly(dimethylsiloxane) diglycidyl ether CAS 130167-23-6** ·
**N-methyltaurine CAS 107-68-6** · **Jeffamine-600 CAS 65605-38-9**. Co-surfactants:
APG 325N, Sipex OLS, Polystep B-25, diutan gum.

Fluorine: CAS 7422-52-8 → **0 F**; N-methyltaurine → **0 F**; assembled S1
siloxane-N-methyltaurate → **0 F** (C16H40NNaO7SSi3). Genuinely fluorine-free.

Acceptance criteria (pan fire test, 3% concentrate, 25 psi / 0.1896 gpm) — **inventor-chosen,
not MIL-PRF-24385**: heptane — application 24 s, coverage 13 s, **extinguishment 24 s**,
**burnback 10 min 29 s**, ~8% blanket open at 9 min 40 s. Acetone — application 90 s,
coverage 20 s, **extinguishment 31 s**, **burnback 20 min 40 s**, ~50% open at 19 min 40 s.

**Family B — US11117008B2, "Siloxane and glucoside surfactant formulation for fire-fighting
foam applications", US Dept of the Navy, filed 2019-03-18** (priority field 2018-04-24
conflicts with the description's stated provisional date 2019-04-24 — flagged).
Formula 1 siloxane: `m = 2–50`, `R` organic incl. –OH, –CH3,
`R′ = –Si(CH3)[OSi(CH3)3]2` or `–S[O–Si(CH3)2]q–O–Si(CH3)3`, q e.g. 2. Formula 2
glucoside: `CnH2n+1`, `n = 1–20`, `x = 0–4`, `y = 0–5` — an alkyl polyglucoside space.
Formula 3 solvent: `p = 4–12`, `z = 1–40`. Drawn formulae are images; substituent ranges
are text. Named: Dow Corning 502W/501W/67A, Momentive Silwet L-77, Gelest SIH6185, BASF
Glucopon 215 CS UP/225DK/600 CS UP, Triton CG425, DGBE. Representative C10 monoglucoside
→ **0 F** (C16H32O6).

Criteria: MIL-F-24385F (28 ft² gasoline pool, <30 s, <1 gal); bench 19-cm heptane pool,
60 s preburn, 180 s cutoff. **RefAFFF benchmarks: extinction 26 s, burnback 562 s, 25%
drainage 317 s, expansion ratio 7.5.** The siloxane formulation needed **9.7 L/m²/min to
reach 90 s extinction** vs RefAFFF 140 mL/min for 30 s — **the patent's own data show the
fluorine-free foam materially worse on application rate.** Fuel resistance: time for
heptane vapour above the foam to reach **1 vol % (LFL)**; degradation = time to destroy a
4-cm layer at 60 °C. Ageing 65 °C / 10 days.

**Caution — possible contradiction:** the Navy patent's named-materials list includes
**Capstone 1157**, a Chemours fluorosurfactant. Whether it is a component of an embodiment
or only the AFFF comparator could not be determined from the region read. **Resolve before
calling this family fluorine-free.**

Unread family members, each likely another Markush: **US11173334** (Tyco), **US11291875**
and **US12290711** (Navy, siloxane-triazoleglucoside), **US12364893**.

Three numbers: **5–6 records, 2 Markush + ~3 specific compounds, 2 independent families.**

---

## R2 — Non-fluorine copper-electrowinning acid-mist suppressant · VERIFIED with CAS

**The brief's "two proprietary non-fluorine surfactant additives, no structures" is wrong —
the patent names them with CAS numbers.**

**US11807952B2, "Acid mist suppression in copper electrowinning", Freeport Minerals Corp,
priority 2021-10-07** (family US12098474, US12448696).

| Compound | CAS | Trade name | nF | Formula |
|---|---|---|---|---|
| Sodium dodecyl diphenyl oxide disulfonate | **25167-32-2** | Calfax DB-45 (Pilot, 45% actives); Dowfax 2A1 (Dow) | **0** | C36H56Na2O7S2 |
| 3,3′-oxybis(2-dodecylbenzenesulfonic acid) — in-bath protonated form | **30260-73-2** | — | **0** | C36H58O7S2 |
| Sodium C9–C22 secondary alkyl sulfonate, avg C15, interior sulfonate | **68188-18-1** | MERSOLAT H95 (LANXESS, 95–100% solid) | **0** | C15H31NaO3S (representative) |

Both commercial materials are **mixtures / isomer distributions** — flag as mixtures, not
single compounds. Patent's generic definition: "a sulfonate is understood to mean a
compound having at least one —SO3⁻ or —SO3H substituent."

Criteria (pilot plant, ~37,000 L electrolyte, 180 g/L H2SO4, 40 g/L Cu, 45 ± 1 °C, sampled
~1 ft above electrolyte over 8 h): **acid mist ~0.18 mg/m³** for 13 ppm powdered licorice
extract + 2 ppm surfactant (15 ppm total active), vs **~0.53 mg/m³** licorice alone and
**~1.25 mg/m³** surfactant alone; **FC-1100 fluorosurfactant baseline dosed at 6 ppm.**
Phase-break time in seconds, ~25 s reduction at ~200 ppm licorice. Surface tension and
current efficiency not reported in the region read (0–100k of 185,556 chars).

Decision-maker asymmetry as predicted: incumbent criterion is a fluorosurfactant dose at
6 ppm; the alternative's is mg/m³ captured mist plus phase-break seconds.

---

## R3 — Non-fluorine chrome-plating fume suppressant · VERIFIED (historic) + REPORTED (current)

**Structures found in an old patent nobody had looked at: US3489662A, "Chromium plating
using fume- and mist-depressant", Merker & Lucca, priority 1966-03-28.**

Enumerable formula **R–A(SO3M)x** — `R` straight or branched alkyl **C1–C30**; `A` aryl,
imidazole or other cyclic group; `M` a metal; `x` 1–4. Named compounds: sodium
heptadecylbenzimidazole monosulfonate · disodium heptadecylbenzimidazole disulfonate ·
sodium heptadecylmethylbenzimidazole monosulfonate · disodium
heptadecylmethylbenzimidazole disulfonate · sodium salt of
N-methylheptadecylbenzimidazoline sulfonic acid. Co-additives: ethoxylated dodecyl
phenols, disodium 4-dodecylated oxydibenzene sulfonate. **Fluorine-free by construction,
0 F.** The patent explicitly contrasts itself with prior-art "tailed fluorocarbon"
blankets, which it says cause pitting in hard chrome.

**Acceptance criterion directly comparable to 40 CFR 63.342: bath surface tension reduced
to ~32 dyn/cm (Ex. I), ~33 (Ex. II), ~32 (Ex. III)** — all inside the 40 dyn/cm
stalagmometer limit.

**Current commercial products remain REPORTED.** CARB approved list
(fumesuppresslistfinal9.21.16.pdf) gives PFOS status and numeric limits, no chemistry:

| Product | Supplier | PFOS status | Stalagmometer | Tensiometer |
|---|---|---|---|---|
| Benchbrite CR 1800 | Benchmark | PFOS | <40 | <35 |
| Clepo Chrome | MacDermid | PFOS | <40 | <35 |
| Fumetrol 140 | Atotech | PFOS | <40 | <35 |
| HCA-6.2 / HCA-4 | Hunter Chemical | PFOS | <32 | <28 |
| **Fumetrol 21 LF** | Atotech | **non-PFOS** | <30 | <27 |
| **Dicolloy CRPF** | ProCom | **non-PFOS** | <32 | <29 |
| **HCA-8.4** | Hunter Chemical | **non-PFOS** | <25 decorative / <33 hard | <22 / <30 |
| **Macuplex STR NPFX** | MacDermid Enthone | **non-PFOS** | <32 | <30 |

(dynes/cm; PFOS products barred from tank addition after 2016-09-21.) Atotech's two current
fluorine-free products disclose no chemistry: **Wetting Agent 100** (A = foam generator,
B = foam controller; "non-PFOS, non-PFAS, fluorine-free"; surface tension **32–42 mN/m**;
passed NESHAP stack test) and **Fumalock** (same two-part architecture, **32–42 mN/m**).
**No patent could be tied to any CARB-listed non-PFOS product.**

**Bonus — confirmed non-chemical substitution: US5997711A, Aon International, priority
1996-06-28.** Mist control by a floating layer of **shredded expanded polystyrene** (Dow
Styrofoam), 3–4 in (76–102 mm) thick, particles to ~3 cm, sp.gr. 0.027–0.064; alternatives
listed include polyolefins, polycarbonates, silicones, urea/formaldehyde, ABS, titanium,
foamed metals and glasses. All fluorine-free. Chrome plating, 660 gal tank, 15 ft² surface,
115–125 °F: **94.5% mist reduction (P < 0.001)** for shredded polystyrene vs **9.0% for
chemical foam alone (P = 0.5651, not significant)**, 64% plastic balls, 52% balls + foam.
Copper electrowinning: **98.5–99.5% reduction**. Internal inconsistency flagged: Ex. II
used a 1–2 in layer while the claims specify 3–4 in.

---

## R4 — Passivated hydrocarbon surfactants for fluoromonomer polymerisation · VERIFIED

**US9074025B2, "Reducing the telogenic behavior of hydrocarbon-containing surfactants in
aqueous dispersion fluoromonomer polymerization", Chemours (orig. DuPont), priority
2010-11-09. The whole 442,823-character text was read in five passes.**

**Correction to our brief: the exemplified passivation is metal-ion (Fe²⁺/Cu²⁺/Mn²⁺/Ni²⁺/
Zn²⁺) passivation, not H2O2/persulfate — every quantified example uses a metal sulfate or
chloride.** Claims do not appear in any Google Patents text region; 400k–end is
citation/legal-event tables only.

Patent's own thresholds: STY increase **≥10%** (pref. ≥20, ≥30); batch-time reduction
**≥10%** (pref. ≥20, ≥35, ≥50); coagulum **≤5 wt%** (pref. 3, 2, 1, 0.5).

**Example 1 (SDS, 1250 g TFE makeup)** — the ">300%" claim, with its numbers:

| Exp | Salt | cation ppm | cation wt% of SDS | surfactant ppm | batch min | solids % | Dv50 nm | coag % | STY g/L·hr |
|---|---|---|---|---|---|---|---|---|---|
| 1 (comp.) | none | 0 | 0 | 1396 | 165.0 | 17.60 | 144 | 1.14 | **43.49** |
| 2 | FeSO4·7H2O | 2.6 | 0.6032 | 424 | 51.2 | 17.94 | 150 | 1.12 | **132.80** |

**That is +205% STY and −69% batch time on these two rows; the prose's "greater than 300%"
and "66% batch-time reduction" do not reconcile with Table 1 as extracted — flagged.**

**Example 4** (1000 g TFE, metal screen): Fe 2.4 ppm → 50.0 min, coag 0.33%, STY 120.50 ·
Cu 1.5 → 64.0, 0.20%, 93.62 · Cu 2.3 → 48.9, 0.26%, 124.02 · Cu 3.9 → 58.9, 0.10%, 101.71 ·
Fe 2.5 → 50.0, 1.02%, 123.64 · ZnCl2 4.3 → 70.0, 1.64%, 91.91.
**Example 5:** Fe 132.80 · Cu 139.35 (coag 0.03%) · **MnSO4 56.68** (125.5 min) ·
**NiSO4 48.90** (146.3 min) — **Mn and Ni essentially fail.**
**Example 3 (scale-up):** Fe, 2200 g TFE → 72.9 min, 27.48% solids, coag 1.66%, STY 162.8 ·
Cu → 76.4 min, coag 0.17%, 150.4 · Fe, 3100 g → 111.7 min, 34.28% solids, coag 1.22%, 148.0.

**Example 6 — the telogenicity-per-surfactant table we wanted** (2200 g TFE):

| Surfactant | salt | surf. ppm | batch min | solids % | Dv50 | coag % | STY |
|---|---|---|---|---|---|---|---|
| SDS | Fe | 627 | 72.9 | 27.48 | 183 | 1.66 | **162.8** |
| SDS | Cu | 659 | 76.4 | 26.99 | 161 | 0.17 | **150.4** |
| **Lankropol K8300** | Fe | 1098 | 125.9 | 26.67 | 199 | 2.52 | **92.9** |
| **Avanel S-74** | Cu | 1366 | 162.8 | 26.27 | 154 | 0.23 | **72.9** |
| **Avanel S-70** | Cu | 994 | 118.3 | 26.33 | 153 | 3.26 | **94.8** |

Ranking: **SDS ≫ Avanel S-70 ≈ K8300 > Avanel S-74**, with K8300 and S-70 both exceeding
2 wt% coagulum.

**Example 7 (timing):** metal with surfactant 51.2 min / STY 132.8 · with
surfactant-addition start 44.9 / 153.2 · **with initial water charge 58.0 min, Dv50 243 nm,
coagulum 9.50% — above the 5 wt% limit**, STY 111.8.
**Example 9 Table A (nucleants, 70 ppm Na2SO3):** no nucleant 358 nm · **Pluronic 31R1
113 nm** · **Avanel S70 119** · **Silwet L7600 130** (PEO-modified PDMS) · **Avanel S74
134** · **Tergitol 100 136** · **CTMAB 160** · **Triton X-100 154 with a 20.9 min
kickoff**, attributed to its aromatic moiety.
**Table D:** SDS 110 min / 188 nm / 34% solids vs **SOS (sodium octyl sulfonate) 134 min /
194 nm / 16%**. **Table E (passivation temperature):** 22 °C → 110.1 min · 30 °C → 109.2 ·
**40 °C → 152.4 min** — the upper end of the 1–50 °C window is counterproductive.
**Example 8 (high solids):** coagulum rises from 724 ppm SDS to ~2000 ppm then falls;
**0.7 wt% at 3881 ppm total SDS**; 59% and 60.4% solids runs both <1 wt% coagulum; all
products DSC first-heat melt ≥336 °C. **Exp. 7 SSG 2.212 → Mn 2,700,000.**

Trade names resolved (all **0 F**): SDS C12H25NaO4S · SOS C8H17NaO3S · Versatic 10 ≈
neodecanoic acid C10H20O2 · Emulsogen SB10 = Na diisodecyl sulfosuccinate C24H45NaO7S ·
Polirol TR/LNA = Na diisotridecyl sulfosuccinate · Avanel S = sodium linear alkyl polyether
sulfonates (generic, enumerable) · Lankropol K8300 = sulfosuccinate (structure not
disclosed) · Triton X-100 C34H62O11 · Tergitol 15-S / TMN = branched secondary alcohol
ethoxylates · Tergitol L = EO/PO copolymers · Pluronic R = difunctional block copolymers ·
Iconol TDA = tridecyl alcohol alkoxylates · CTMAB C19H42BrN · Silwet L7600 = PEO-pendant
PDMS.

**One name in that list is fluorinated: PolyFox (Omnova) — the patent itself describes it
as "hydrocarbon-containing with minor fluorine substitution."** nF>0.

**US12460020 was not fetched** — unverified.

---

## R5 — Non-fluorinated epilame · UNCERTAIN · "claimed but never exemplified"

**No non-fluorinated epilame composition has ever been reduced to a working example.**

**EP2684942A1, "Agent for the surface epilamization of an article", Swatch Group Research
and Development SA, priority 2012-07-10, status WITHDRAWN.** Claim 1 is **A–F**: `A` =
anchor from silane, hydroxyl, catechol (incl. dopamine, nitrodopamine), phosphate,
phosphonate, carboxylic acid, amine (incl. polyamine), thiol, or combinations; `F` =
branched polymer backbone **10–300 nm** (pref. 120–180) with **2–50 side groups**
(pref. 7–13), at least one being **C1–C20 hydrocarbon *or* perhalogenated C1–C20
hydrocarbon** (narrower C8–C14). **The claim does cover a fluorine-free embodiment — but
the only monomer actually synthesised and tested is
3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,10-heptadecafluorodecyl acrylate, nF = 17
(C13H7F17O2).** Other reagents: BPCS initiator, 10-undecen-1-yl-2-bromo-2-
methylpropionate, CuBr/CuBr2/PMDETA ATRP, chloroplatinic acid hexahydrate.

Measured contact angles: water **125°** · benzyl alcohol **108°** · ethylene glycol **96°** ·
**Moebius oil 9010 84°** (86° after several cleanings) · **Moebius testöl 3 72°** (73°).
BPCS initiator layer 77 ± 2°, 1.8 ± 0.1 nm; final coating 5–30 nm.

**US2022/0334538A1, "Method for manufacturing an epilame mechanical part", ETA SA
Manufacture Horlogère Suisse** (Huot-Marchand). Claims 1–19 cancelled; first live claim is
**20**, a *deposition method* — collimated/localised beams, either two liquid beams
solidifying on contact or a fixed nozzle with substrate reorientation, then laser-sintering
or photo/chemical crosslinking. Second material generic (e.g. epoxy; one example uses
two-component Araldite with 1,4,7,10-tetraazadecane). **It does not state fluorine status
for its own composition**; its only fluorine reference criticises prior-art dip-coating
epilames whose solvents are "based on fluorinated compounds."

**Acceptance criterion, the most transferable number in this class: lubricant contact angle
25–60°, achieved because the epilame gives 20–30 mN/m against a watch oil at ~35 mN/m —
a required Δ of 5–15 mN/m.** A surface-energy target, not a route-specific test.

**Tag: hypothetical for the fluorine-free case** — a Markush space with no exemplified
member is not a screening candidate under Rule 5.

---

## R6 — PFAS-free ski glide wax · VERIFIED (one commercial product) + hypothetical

**US11021633B1, "Snow Equipment Wax Formulation", mountainFLOW eco-wax LLC, filed
2020-01-03, granted 2021-06-01.** Claim 1: ≥65 wt% candelilla + sunflower wax; ≥20 wt%
pillar-blend soy wax (mp ≥130 °F); ≤15 wt% other waxes, natural plant oils, hydrogenated
plant oils. Also carnauba, jojoba oil, colourants/fragrances/antioxidants ≤1 wt%.
**Commercial, fluorine-free, 0 F** — but all components are **natural-product mixtures**,
not single compounds (CAS exist at mixture level). Moulding ~175 °F.

**The patent states no quantitative acceptance criterion at all** — no coefficient of
friction, no contact angle. It claims only parity with a petroleum wax over two courses,
described as "statistically significant." **An unverifiable acceptance claim; record it as
such.**

**Swiss Innosuisse project (ZHAW IMPE + SUPSI + Swiss-Ski), "Water- and dirt-repelling,
long lasting skis by combining micro and molecular structuring", started January 2025,
metadata end ≈ January 2028.** Lead Prof. Martin Winkler; deputy Dr. Giulia Morgese; team
Xin Fan, Valentina Milani, Toni Schneider. Approach: covalently bind **hydrophobic
siloxane-rich macromolecules and/or nanoparticles** onto the microstructured **UHMWPE** ski
base, with simulation used to identify key molecular features. **No molecules named, no
publications, no patents, no measured values.** The page states a satisfying universal
replacement for perfluorinated waxes "is currently missing."
**Our brief's "newly synthesised wax molecules" is not substantiated by the project page.**

Incumbents US5202041, US5547594, US5914298 are perfluorinated glide waxes; **this class has
no shared quantitative criterion at all on either side — a real gap, not a route bias.**

---

## R7 — PFAS-free architectural coatings · VERIFIED (SMP) · commercial + patented

**US11104762B2, "Silicone-modified polyester coating", Valspar Sourcing (current assignee
listed as Sherwin-Williams, Google flags as possibly inaccurate), priority 2013-12-17.**
Claim 1 (method): make a siliconized polyester from **≥30 wt% of a hydroxy-functional
silicone compound**, react with a hydroxy-functional compound to give a siliconized
hydroxy-functional polymer having **predominantly silyl ether functionality**, then
esterify to an **acid number of 5 to 6**, then blend with a crosslinker in a liquid carrier.

Structure: polysiloxane **[R2SiO]n** with `R` = C1–C12 alkyl (methyl/ethyl pref.), C1–C12
alkoxy (methoxy/ethoxy pref.), or aryl (phenyl pref.), bearing reactive OH/alkoxy/silanol;
**Mn 500–1200** (range 100–2000), Mw ~1000–2400 (200–4000). Linkage is **–Si–O–Si–R silyl
ether, confirmed by liquid ²⁹Si NMR — the patent's own structural descriptor.**

Polyester monomers, all **0 F**: diols neopentyl glycol (C5H12O2), trimethylolethane
(C5H12O3), 1,6-hexanediol, trimethylolpropane, ethylene glycol, HPHP; diacids isophthalic
(C8H6O4), terephthalic (C8H6O4), adipic (C6H10O4), phthalic anhydride, maleic anhydride.
Named: **Dow Z6018** hydroxy-functional silicone, FASCAT 4201 and Tyzor TBT catalysts,
CYMEL 301/303/385 and RESIMENE melamine crosslinkers, AROMATIC 150/100 solvents.
Silicone:hydroxy ratio 1:3, pref. 1:2 (claim 10); Example 1 charges work out to ~60%
silicone.

Criteria: final acid number **<7.0** (6.0 achieved; description allows <20, pref. 4–10 or
5–6); Gardner-Holt viscosity **U½ at 57.2% solids**; Gardner colour **1**, haze-free;
**OH number ≥85**; coil cure **8–25 s to 200–250 °C peak metal temperature**; solids
30–65 wt%. Example 2 gelled at acid number ~16 and was discarded.

**The patent never mentions AAMA 2605, Florida exposure or gloss retention** — its Test
Methods section is empty and it claims only "equivalent or improved weathering." **So the
route-bias point stands and sharpens: AAMA 2605 names the incumbent resins (70% PVDF or
FEVE) and the SMP patent does not even attempt that benchmark. The two sides share no
criterion.**

**Super-durable polyester** unresolved within budget — structurally the same monomer set
minus the silicone (high neopentyl-glycol / isophthalic-terephthalic polyester). Candidates
unread: EP1328593B1, US4197353, US7129310, US7396893, US11299594, US5623027, US4370441.

**Rule 2: FEVE (Lumiflon) and PVDF are both fluoropolymers (nF ≫ 0) and are the
*incumbents* the standard is written around; only SMP and super-durable polyester are
nF = 0.**

---

## R8 — Fingerprint-development carrier solvent · VERIFIED with CAS · **and it is fluorinated**

**AMOLEA AS-300 resolved.** Composition from the TURI CleanerSolutions P2OASys entry:
**CAS 1263679-68-0 at 89%**, **CAS 1263679-71-5 at 10%**, plus **1% stabiliser declared a
trade secret.**

TCI Chemicals product C3724 confirms **CAS 1263679-68-0 = (Z)-1-chloro-2,3,3-
trifluoroprop-1-ene, HCFO-1233yd(Z)**, C3H2ClF3, MW 130.49, **bp 54 °C** — matching AGC's
stated bp exactly. CAS 1263679-71-5 is the (E) isomer (TCI notes ca. 10% E-isomer,
mirroring AGC's 89/10 split).

SMILES `Cl/C=C(\F)C(F)F` and `Cl/C=C(/F)C(F)F`; **RDKit nF = 3 each.** AGC describes the
line as "based on HCFO chemistry," **GWP <1**, Kb 48 (AS-300) and 118 (AS-300AT), AS-300TF
qualified to Boeing BAC-5408 and A-A 59150; AS-300AT blend composition undisclosed.

**So Option B of the Dstl/Home Office HFE-7100 replacement programme is a
hydrochlorofluoroolefin carrying three fluorines — fluorinated, nF = 3, VERIFIED.** The
clearest Rule 2 case in the sweep. Option A remains flammable petroleum ether (a
distillate mixture, 0 F, no single structure). The "substantial ink running" failure was
not re-verified.

---

## R9 — UHMWPE bridge-bearing sliding material · VERIFIED · **confirmed deployed substitution**

**MSM is specified as UHMWPE in a European Technical Assessment — far stronger provenance
than a vendor flyer: ETA-06/0131 (8.03.01-111/25), DIBt**, "Ultra High Molecular Weight
Polyethylene (UHMWPE)", exact composition confidential. Polymer, 0 F. Replaces PTFE
sliding plates in structural and bridge bearings (Maurer SE).

**Same properties on both sides for once, so a direct comparison is possible:**

| | MSM (UHMWPE) | PTFE |
|---|---|---|
| µmax, dimpled + lubricated vs austenitic steel / hard chrome | 0.010–0.06 (−5 °C), 0.013–0.08 (−35 °C), 0.018–0.08 (−50 °C) | 0.08 at −35 °C |
| Temperature range | **−50 to +80 °C** certified (>+48 °C short periods only) | ~−35 to +48 °C |
| Char. compressive strength, long-term, main sliding surface | **180 MPa ≤35 °C**, 135 at 48 °C, 105 at 60 °C, 90 at 70 °C, 75 at 80 °C; guides 60 → 25 MPa | ~half of MSM per vendor |
| Short-term seismic | 240 MPa to 48 °C | — |
| Total slide path | 125,000 m (dimpled vs austenitic steel); 25,000 m (vs MSA® or undimpled guides) | — |
| Design life | ≥50 years (vendor) | 10 years assumed in guides |

Undimpled MSM guides: µ = 0.031 / 0.038 / 0.048 at −5 / −35 / −50 °C. **The flyer and the
ETA disagree on µ at −35 °C (0.10 vs 0.013–0.08) — prefer the ETA**; the flyer figure is
pressure-independent and the ETA's is a pressure-dependent formula.

---

## R10 — NEW CLASS: fluorine-free textile durable water repellents · VERIFIED

**A whole class with open structures that was not on our list.
US11072885B2, "Fluorine-free water-repellent composition", Archroma IP GmbH (Wolfgang
Knaup), priority 2014-07-04 (EP 14002305.2), granted 2021-07-27.**

Enumerable Markush, polyacrylate (A) from **(M1) CH2=CR³COO–R¹** (required), **(M2)
CH2=CR³COO–R²** (required), **(M3) CH2=CR³–X–R⁴** (optional), with `R¹` = 1–8 C (pref.
C1–C6 alkyl), `R²` = **9–40 C** (pref. C12–C40 alkyl), `R³` = H / CH3 / C2H5, `X` = COO or
CONH, `R⁴` = glycidyl or **CH2(CH2)n–OR⁵** with n = 1–10 (pref. 1–4), `R⁵` = H or 1–6 C.
Plus **(B) wax, mp 50–130 °C** (pref. 60–90), paraffin preferred — **CAS 8002-74-2, mp
68–74 °C**; optional (C) blocked isocyanate, (D) organic polysiloxane, (E) melamine resin
each 0–40 wt%; (F) amphoteric (betaine or amine N-oxide) 0.1–3 wt%; carrier 0.1–90 wt%.
(A) 5–90 wt%, (B) 5–90 wt%. Excludes N-methylol and chlorine-containing compounds.
**The patent defines its own fluorine criterion explicitly: "fluorine-free means that the
composition is made from components which do not contain fluorine" — 0 F throughout.**
Initiator 2,2′-azobis(2-amidinopropane) dihydrochloride. Named commercials: Arkophob
DAN/SR, Cassurit FF, Ceraperm SFC, Cerol EX (Archroma); Phobol XAN, Phobotex JVA
(Huntsman); Ruco-Guard WEB (Rudolf); Powersoft FE 55, Wacker Finish WR 210 (Wacker);
Freepel 1225 (Emerald).

**Acceptance criteria with published standards on both sides — unusually good for this
project:** wetting resistance per **AATCC 11-2010**; spray rating per **AATCC 22-2010 /
ISO 4920 (EN 24920)** 0–100 (100 no wetting, 90 slight random, 80 at spray points, 70
partial beyond, 50 complete face wetting); wash durability **10 cycles per DIN ISO 6330 at
40 °C** then tumble 60–65 °C / 30 min; wax mp per **ASTM D938-05 / DIN ISO 2207:1983**.
Results: initial spray **100** for most examples; after 10 washes **~50–70 at 50 g/L** and
**~70–90 at 70 g/L**, rising to **~80–90 and ~90–100** with 10 g/L Cassurit FF added.
Application: cotton 200 g/m², 80% pick-up; polyester 100 g/m², 60% pick-up; dry
160 °C / 3 min. **Table-to-example mapping was garbled in the extract — treat post-wash
numbers as ranges.**

At least eight more in this class, indexed and unread: US10941315, US12338362, US12351732,
US12540245, US9234311, US11840803, EP4355944A1. **A richer structural seam than most of
our original ten.**

---

# Roll-up

**Machine-readable structures now in hand — 7 of 9 original classes, plus 1 new = 8 of 10.**

| Class | Status | What exists |
|---|---|---|
| R1 foam | **VERIFIED** | 2 Markush + 3 specific compounds + 4 CAS precursors |
| R2 Cu electrowinning | **VERIFIED** | 3 CAS numbers |
| R3 chrome fume | **VERIFIED (historic)** / REPORTED (current) | R–A(SO3M)x Markush + 5 named compounds; current CARB products still structureless |
| R4 fluoromonomer surfactants | **VERIFIED** | ~14 trade names resolved, full example tables read |
| R5 epilame | **UNCERTAIN** | Markush covers fluorine-free; zero fluorine-free examples exist |
| R6 ski wax | **VERIFIED (mixtures)** | natural-wax claim; Swiss project has no molecules |
| R7 coatings | **VERIFIED (SMP)** / REPORTED (super-durable polyester) | [R2SiO]n + named monomers |
| R8 fingerprint solvent | **VERIFIED** | 2 CAS, nF = 3 |
| R9 bridge bearings | **VERIFIED** | UHMWPE per ETA |
| R10 textile DWR | **VERIFIED** | full acrylate Markush + paraffin CAS |

**Still without structures: 2.** The *current commercial* non-PFOS chrome fume suppressants
(Fumetrol 21 LF, Dicolloy CRPF, HCA-8.4, Macuplex STR NPFX, Atotech Wetting Agent 100,
Fumalock) — all disclosed only as "surface-active agents," no patent tied to any. And the
Swiss PFAS-free ski-wax chemistries — a research programme with no named molecule.

## "PFAS-free" alternatives that turned out to be fluorinated (Rule 2)

- **AMOLEA AS-300 — nF = 3**, HCFO-1233yd(Z)/(E), the Dstl/Home Office Option B. VERIFIED by CAS.
- **EP2684942's only exemplified epilame — nF = 17** (heptadecafluorodecyl acrylate), from a
  patent whose claim permits fluorine-free embodiments.
- **PolyFox (Omnova)**, named in US9074025's own hydrocarbon-surfactant list and described
  there as fluorine-substituted.
- **FEVE (Lumiflon) and PVDF** in R7 — fluoropolymers, and what AAMA 2605 is written around.
- Possible: **Capstone 1157** in the Navy fluorine-free-foam patent US11117008 — role
  unresolved, needs checking.

## Confirmed successful substitutions — deployed, not aspirational

1. **MSM UHMWPE for PTFE** in structural bearings, with an ETA and a numeric criterion set
   superior to PTFE on temperature range and compressive strength.
2. **Non-fluorinated alkyl-benzimidazole sulfonates** for chrome fume suppression, hitting
   32–33 dyn/cm against the 40 CFR 63.342 limit of 40 — plus the entire CARB non-PFOS
   column, which proves commercial substitution happened even though the chemistry is
   undisclosed.
3. **Shredded-polystyrene floating blanket**, 94.5% chrome mist reduction vs 9.0% for
   chemical foam — a substitution that replaces the chemical entirely.
4. **mountainFLOW natural wax**, commercial.
5. **Freeport's licorice-extract + sulfonate** combination, pilot-plant proven at 0.18 mg/m³.

## Contradictions of our own brief (Rule 8)

1. **"No PFAS replacement class has machine-readable structures anywhere" — refuted, 8 times
   over.** The patent route works, and better than expected.
2. **R2's "two proprietary additives, no structures" — refuted.** US11807952 names them with
   CAS 25167-32-2 and 68188-18-1.
3. **R3's "find the patents behind the listed products" is the wrong question** — no patent
   maps to a CARB-listed non-PFOS product, but a 1966 patent already published a
   fluorine-free Markush meeting the modern regulatory criterion. **The structural gap in
   R3 is a disclosure gap, not an invention gap.**
4. **R4's passivation chemistry is mischaracterised in our brief.** Exemplified route is
   metal-ion (Fe/Cu) passivation; H2O2/persulfate appears in no quantified example. And
   Example 1 Table 1 gives **+205% STY, not "over 300%"** — prose and table disagree.
5. **R6's "newly synthesised wax molecules" is not supported** by the ZHAW project page.
6. **R5 is not a flat "does a non-fluorinated epilame patent exist?"** — one exists whose
   *claim* covers fluorine-free embodiments while its *examples* are all C8F17. **The most
   interesting negative in the set: claimed, never made.**

## Unreachable / not fetched — exact URLs

- `https://patents.google.com/patent/US12460020/en` — R4's second patent.
- `https://patents.google.com/patent/US11173334/en`, `.../US11291875/en`, `.../US12290711/en`,
  `.../US12364893/en` — further R1 Markush structures.
- `https://www.gov.uk/government/publications/hfe-7100-replacement-research` and
  `.../finding-a-replacement-for-hfe-7100` — the "ink running" failure is unverified here.
- `https://doi.org/10.1007/978-3-032-00102-3_35` — the Springer chapter; R2 was solved via
  the patent instead.
- `https://patents.google.com/patent/EP1328593B1/en`, `.../US7129310`, `.../US7396893`,
  `.../US11299594` — super-durable / siliconized polyester.
- `https://patents.google.com/patent/US10941315/en`, `.../US12338362`, `.../US12351732`,
  `.../US12540245`, `.../US9234311`, `.../US11840803`,
  `https://data.epo.org/publication-server/rest/v1.2/patents/EP4355944NWA1/document.html` —
  the R10 class.

## Tooling report — keep this

`patents.google.com` is reachable **only via WebFetch** — direct `curl` is refused by the
egress proxy (`connect_rejected, HTTP 403`). `patentimages.storage.googleapis.com` PDFs,
`data.epo.org/gpi`, `ww2.arb.ca.gov`, `www.dibt.de`, `atotech.com`, `tcichemicals.com`,
`cleanersolutions.org`, `zhaw.ch`, `maurer.eu` and `pfonline.com` all fetched fine.
`image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/<number>` appears in search
results as a direct full-text PDF route and is worth trying as a second source.
**WebFetch reads 100k characters per call and reports the next offset — reading a 443k-char
patent takes five calls, and asking specifically for "table rows verbatim" is what makes
the numbers come back.**

## Criteria and descriptors recorded as the patents state them (Rule 0)

STY g/L·hr · batch time min · coagulum wt% · SSG→Mn · DSC melt °C · Dv(50) nm · surface
tension dyn/cm and mN/m · HLB · acid number · OH number · ²⁹Si NMR silyl-ether fraction ·
contact angle ° · spray rating (AATCC 22) · acid mist mg/m³ · µmax · MPa · slide path m ·
extinction and burnback s · LFL vol %.
