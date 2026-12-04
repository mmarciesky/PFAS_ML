# The denominator, and what fraction of it we actually cover

Written 2026-11-25, after five agents and local verification of every headline
count. Supersedes the coverage statements in earlier documents.

---

## 1. How many applications are there for PFAS?

**64 top-level use categories** — 21 industry branches plus 43 other use
categories — from Glüge et al. 2020, *Environ. Sci.: Processes Impacts* **22**,
2345, counted by enumerating Table 1. The paper itself never states the
integer. Beneath them sit **more than 200 subcategories** mapped to more than
1,400 individual substances.

### A correction to my own brief

I told the agents Glüge spans "roughly 14 industrial branches." **That is
wrong, and the error has a specific shape: 14 is ECHA's number, not Glüge's.**
ECHA's Annex XV summary states that fourteen sectors and applications were
addressed in detail. Glüge has 21 branches plus 43 other categories. I
conflated two taxonomies, and **any coverage fraction computed against 14 is
wrong by construction.**

### The subcategory layer is not usable as a divisor

Glüge's subcategory counts do not reproduce: Table 1's per-branch counts sum to
**81** while the text states **87**, and Table 4 names more subcategories for
some branches than Table 1 counts. A denominator that cannot be recomputed
from its source is not a denominator. **We report no subcategory-level
fraction.** The ">200 subcategories" figure is sound as a magnitude and useless
as a divisor.

This also explains why the three branch agents disagreed: A counted 77
subcategories in its branch, B counted 79 named uses in 23 categories with a
stated ±6, C claimed 21 of the 64 top-level categories. They were counting at
different levels of a layer that is itself inconsistent. **The 64 is the only
reproducible number and it is the one we use.**

### The regulatory taxonomy is a moving target and a narrower one

| source | unit | count |
|---|---|---|
| Glüge 2020 | top-level use categories | **64** |
| ECHA Annex XV (Feb 2023) | sectors addressed in detail | **14** (15 Table 1 rows, less "Manufacture") |
| ECHA updated dossier (Oct 2025) | sectors | **23** |
| ECHA use mapping (5 Nov 2025) | sectors | 13, going to 15 as electronics and PFAS manufacturing are added |
| Gaines / NEWMOA 2024 | use categories | 17 |

So any regulatory crosswalk dated 2023 is stale. And ECHA's dossier
**explicitly does not address** industrial and chemical-industry uses, sealing
applications, pulp and paper, military and defence, or laboratory equipment —
which means **seals and gaskets, the largest fluoroelastomer tonnage use
anywhere, are absent from the regulatory enumeration altogether.** Glüge is the
baseline; ECHA is a cross-check that is narrower by construction.

The one place ECHA is *better*: Glüge is from 2020 and has **no category at
all** for hydrogen and electrolysis, data-centre immersion cooling, battery
binders as distinct from "lithium batteries", or PV backsheets. ECHA's 2025
mapping has all of them. For the fluids and energy branch, ECHA is primary.

### The enumeration has saturated

The manager agent went looking for categories the reviews miss and **found
none.** Every candidate addition from ECHA 2025, Gaines, OECD's side-chain
fluorinated polymer report, the EEA polymer report and the CPSC consumer
white paper maps into one of Glüge's 64. Gaines's apparent additions are
*historical or discontinued* uses — the Fluosol blood substitute (1978–94),
EtFOSA and lithium-PFOS pesticides, POSF-based AFFF to 2002, PFOS chrome
plating to 2012 — plus dry cleaning, all of which sit inside existing Glüge
categories. ECHA 2025's eight apparently new sectors are regulatory re-cuts of
ground Glüge already covers.

**Nobody needs another enumeration sweep.** The open question is not the
category count. It is compound weighting — and that needs the Glüge SI, which
is the one real gap (see §5).

---

## 2. How much do we cover?

**15 of 64 — 23 per cent.**

The figure rests on a distinction that had not been drawn before and that
governs everything:

**Most of what we have catalogued is not use-coverage at all.** logKow, logKaw,
k(OH), ECOTOX, CATMoS, the redox sets and hTTR are **cross-cutting hazard and
fate endpoints**. They apply identically to all 64 categories and therefore
discriminate between none of them. They answer *"is this molecule a problem?"*
A replacement screening platform also has to answer *"will this molecule do the
job?"*, and only the second is use-coverage.

Scoring COVERED only where a **function-specific** endpoint has a dataset with
50 or more fluorinated compounds actually in hand:

**Covered (15):** Biotechnology · Chemical industry · Electronic industry
(marginal, n=51) · Energy sector · Semiconductor industry · Automotive ·
Cleaning compositions · Coatings, paints and varnishes · Electronic devices ·
Optical devices · Paper and packaging · Particle physics · Printing · Tracing
and tagging · Water and effluent treatment.

**Named but unworked: 34. Entirely absent: 15.**

Among the absent, several are absent only because the search ran at the wrong
level: Aerospace, Building and construction, Machinery, Nuclear industry,
Pharmaceutical industry, Watchmaking, Ammunition, Conservation of books,
Fingerprint development, Flame retardants, Household applications, Lubricants
and greases, Metallic and ceramic surfaces, Music instruments, Stone and
concrete.

### The verification that decided the number

The manager put coverage at **23 per cent if two assets hold and 9 per cent if
they do not**, because ten of the fifteen covered categories depend on
PolyOmics refractive index and OpenPoly gas permeability — and both download
directories in its own session were empty. It marked them REPORTED, not
VERIFIED, and called re-checking them the highest-priority verification in the
project.

**Both are on this machine and both hold.** Verified today with RDKit
substructure classification rather than a fluorine count:

| dataset | rows | unique structures | fluorinated | **PFAS (OECD)** | **C4+ chain** | C6+ | C8+ |
|---|---|---|---|---|---|---|---|
| **OpenPoly** | 13,116 | 12,804 | 1,576 | **1,364 (87 %)** | **151** | **91** | **31** |
| PolyMetriX Tg | 7,367 | 7,367 | 967 | **856 (89 %)** | **101** | 64 | 20 |
| PolyOmics refractive index | 5,810 | 3,995 | 3,817 | **3,594 (90 %)** | **9** | 3 | 1 |
| OPERA LogP | 13,963 | — | 1,186 | **510 (43 %)** | **25** | 17 | 10 |
| AtmVOCkin k(OH) | 289 | 289 | 289 | **244 (84 %)** | 23 | — | — |

So coverage stands at **23 per cent**, and the ranking of our own assets has
changed completely.

---

## 3. The error pattern that reorders everything: a fluorine count is not a PFAS count

Every headline in our catalogue was reported as "N fluorinated", which is an
`nF > 0` test. That test counts monofluorinated aromatics and fluorinated
pharmaceuticals as PFAS.

On **OPERA LogP**, which we have been calling the strongest find in the project,
the gap is severe. 1,186 fluorinated is confirmed. But only **510 are PFAS** by
the OECD-style test, and only **25 have a perfluoroalkyl chain of four carbons
or more.** The fluorinated subset is dominated by fluorobenzoic acids, a
fluorinated steroid, a cephalosporin, and flurbiprofen- and diclofenac-like
molecules. **For C4+ perfluoroalkyl chemistry the training support is 25
compounds — a 47-fold overstatement.**

**The fairness correction matters as much as the finding.** This does not
devalue the asset, because the platform screens **PFAS-free alternatives** too,
and a 13,963-record logP set — its 676 fluorinated non-PFAS and its
non-fluorinated bulk included — *is* the alternatives chemical space. The asset
is **mislabelled, not weak.** Relabel it "13,963 records for alternatives
space; 510 PFAS; 25 C4+ perfluoroalkyl" and it is honest and still strong.

### Three consequences

**k(OH) is vindicated and moves up.** AtmVOCkin is **84 per cent PFAS** against
logKow's 43 per cent, and matches it on long-chain depth (23 against 25) with a
quarter of the records. The three earlier agents who independently ranked k(OH)
their best target were right, and more right than they knew.

**The polymer sets are the real long-chain assets.** OpenPoly has **151
compounds with a C4+ perfluoroalkyl chain, 91 at C6+, 31 at C8+** — six times
OPERA LogP's depth and the best in the project by a wide margin. PolyMetriX Tg
has 101 at C4+. These are the only datasets we hold with real depth in the
chemistry the regulators actually care about. **And OpenPoly is the dataset none
of the first four agents reached.**

**Stop calling logKow the strongest find.** On PFAS enrichment and long-chain
depth together, the order is OpenPoly, then PolyMetriX Tg, then k(OH), then
OPERA LogP.

### A methodological note that invalidates some counting

Regex chain-counting **silently undercounts branched SMILES**, because nested
branch notation breaks `(F)(F)` adjacency. The manager's own first pass found 1
long-chain compound in AtmVOCkin where RDKit finds 23. Every perfluoroalkyl
chain count in this project must be a graph traversal, not a string match. The
reusable implementation is in `25_tg_pfas_classify.py` and
`26_verify_polymer_assets.py`.

---

## 4. Provenance corrections, including to my own claims

**PolyOmics refractive index is computed, not experimental.** The file carries
a `qm_method` column and its refractive-index columns are
`refractive_index_sos_486 / _589 / _656` — sum-over-states calculations. We had
it catalogued as the HOMO–LUMO gap model's home with "5,730 rows / 3,995 unique
fluorinated structures." **Using a sum-over-states refractive index to validate
a DFT-trained gap model is DFT against DFT.** It is a descriptor source, not a
label source. Also worth flagging: **942 of its 5,810 SMILES do not parse**, 16
per cent.

**OpenPoly's ionisation potential and electron affinity are DFT, not
experimental.** We recorded "51 fluorinated each, experimental." Both polyVERSE
and PolyBench26 describe the identical counts as DFT-computed. If those entries
are being used as experimental anchors anywhere, that must be fixed.

**I was wrong that CERAPP and CoMPARA have no experimental labels.** I read a
truncated field listing. CERAPP carries `Observed_class_binding` on 7,283
records, **445 fluorinated**, with literature sources on the same rows;
CoMPARA carries `BD_class_Exp` on 31,778 records, **2,124 fluorinated**. Both
remain weak targets, but for the real reason: the labels are **binary
Active/Inactive and severely imbalanced** — CoMPARA is 79 per cent Inactive —
with graded potency on only about 200 to 250 fluorinated per assay, and a
binary class cannot be regressed against a continuous descriptor. Had my
"no labels at all" reasoning stood, we would have discarded 445 fluorinated
ER-binding labels that demonstrably exist.

**The logKaw entry is correct, and it is the model for the rest.**
`henry_fluorinated_measured.csv` holds 412 rows across 192 species; restricting
to the per-row `htype == 'M'` tag gives **exactly 232 rows, 114 species, 75
references**, matching the catalogue. That avoided a 3.6-fold overstatement by
using a per-row provenance column. Two caveats to attach: **21 of the 114 are
CFCs or HCFCs** rather than organofluorine, so the PFAS-relevant count is lower
than 114; and **the 0.254 noise floor rests on only 45 species having
replicates**, a quarter of the set.

**New instance — RadonPy / PI1070 is simulation output.** All 1,077 monomers'
property columns are MD-simulated with ensemble statistics, and it also carries
`qm_homo_monomer`, `qm_lumo_monomer`, `qm_dipole_monomer`. Counting any of it as
an endpoint is a provenance error; using the `qm_*` columns to validate the
HOMO–LUMO or dipole models is circular. Descriptor source only.

**SurfPro is 30-fold weaker than its row count.** 1,503 rows, all unique
SMILES, but only **51 fluorinated** — 50 with CMC, **18** with air–water surface
tension at CMC, 6 with pC20, across 11 reference strings. Separate trap in the
same file: the **`pf_chain` column is chain length, not a boolean** — read as a
flag it yields one compound. Since surface tension and CMC are load-bearing for
roughly twelve of the 64 categories, **18 fluorinated surface-tension values is
the single biggest gap in the project**, not a covered base.

**CATMoS checks out exactly**, with one refinement that applies the rule to
itself: the 772 experimental fluorinated records are **749 unique InChIKeys** —
23 duplicate structures.

**Hansen is 67 fluorinated but only 33 PFAS and 6 with a C4+ chain.** Four of
the fifteen covered categories rest on that set. Six compounds deep in
regulatory-relevant space needs saying out loud.

---

## 5. Model-binding rulings, updated

Carried forward: **dipole is NONE for radiative efficiency** (band intensity
goes as Σ|∂μ/∂Q|², and SF₆, CF₄ and C₂F₆ have permanent dipole exactly zero by
symmetry); **K_oa from logKow and logKaw is a tautology**.

**New (c): dielectric constant is DIRECT for dipole, not indirect.** The
Onsager–Kirkwood relation makes static permittivity an explicit function of
permanent dipole and polarisability. If an earlier round demoted dielectric
endpoints, overturn it — this is the best unexploited binding the dipole model
has. **It must be stated with Agent A's symmetry split**, which is not a
contradiction but the same rule in two halves: **DIRECT for asymmetric repeat
units (PVDF, PVF, ECTFE, THV, fluorinated polyimides); NONE for symmetric
perfluorinated backbones**, where –CF₂–CF₂– has zero net dipole and ε′ is purely
electronic.

**New (d): the K_oa tautology has two siblings sitting in the working
directory.** `KOA_QR.sdf` is physically present, so ruling (b) will be
rediscovered unless flagged. Worse, **`BCF_QR.sdf` is also present, and BCF
regression models are conventionally built *from* logKow** — claiming BCF as
independent validation of the logKow model is the same tautology in a different
coat. Both ruled NONE pre-emptively.

**New (e), narrowing (a):** the correct molecular endpoint for refrigerant GWP
is the **integrated IR absorption cross-section**, which is a perfectly
computable DFT quantity — just not one of the seven. So the defensible
statement is "none of the seven models binds GWP", **not** "GWP is
unmodelable". Agent C makes the constructive version concrete: an **eighth model
on computed IR intensities**, for which MPcules already ships vibrational modes
and IR data on 172,874 molecules.

**New (f) — and this one is a contradiction inside an entry I logged as a
strength.** The dipole→Hansen δP entry says δP is *definitionally*
dipole²/molar volume. **If that is true, predicting δP from a computed dipole is
a tautology and ruling (b) applies** — worth nothing as validation. If instead
those δP values came from solubility-sphere fitting, as canonical Hansen values
do, then it is a genuine independent target but **not definitional.** It cannot
be both. The Hansen literature contains both kinds, so **the 67-compound set
almost certainly mixes them** — which is the per-row-provenance check in a
non-toxicology dataset. `HSP_SMILES.csv` carries only δD, δP, δH with no
provenance column, so this cannot be resolved from the file.

Agent C independently reported the published equation **δP = 37.4·μ/√V**,
refitted to 36.1 on 633 values, and called the dipole model a drop-in
replacement for its input. **That is precisely the Hansen–Beerbower route —
i.e. the tautology side of the fork.** Three checks converge on one entry we
had logged as a strength. **It must be resolved before anything is published on
it.**

**logKow's neutral-only constraint bites less than feared, and differently.**
Of the 1,186 fluorinated OPERA LogP compounds, only **70 carry a carboxylic
acid, 8 a phosphorus acid, and none a sulfonic acid.** So the subset is not
acid-dominated and the constraint does not undermine its validity. But it bites
exactly where the platform cares most: **perfluoroalkyl carboxylic and sulfonic
acids are anionic at environmental pH and essentially absent from the training
set.** That is a **coverage** problem, not a validity problem — a more honest
framing than ours. Claims about PFOA- and PFOS-class logKow stay INDIRECT. The
fair-comparison exemption holds only where the incumbent is also a computed
neutral logP such as XLogP3.

**BDE's scope overturn is confirmed and applied**, with the residual caveat
sharpened to a concrete experiment. 14 bond types, C–H at 748 rows across 242
parents, absolute 48.6–188.4 kcal/mol, three solvents, both charge states,
parent-level holdout MAE 1.036 and R² 0.984. C–H is 6 per cent of training
rows, and C–H abstraction is the *dominant* k(OH) channel for hydrofluorocarbons
and fluorotelomers — most of the AtmVOCkin set. **So the project's top-ranked
target leans on the weakest 6 per cent of BDE training.**

**The fix, and it is the single best-posed experiment to come out of this
sweep:** AtmVOCkin's 289 rows are 289 unique SMILES, record count equals
compound count, and **167 of them carry full Arrhenius A and B parameters.**
Evans–Polanyi relates bond strength to the **activation energy**, not to the
rate constant. **So the 167-compound Arrhenius subset is the correct place to
test the BDE→k(OH) claim, and it is a materially stronger test than 298 K rate
constants.** Derive the C–H-specific error on the 748-row subset first, then
test against activation energies.

And one more split nobody in the literature has drawn, from Agent C: for
**saturated** HFCs and HFEs the OH sink is H-abstraction, so BDE is the right
descriptor. For **unsaturated** HFOs and HCFOs the sink is OH **addition** to
the C=C, so **BDE is the wrong descriptor and frontier-orbital energies are the
right ones.** Two mechanisms, two models, one endpoint.

---

## 6. Searching at the wrong level of abstraction — now proven, not suspected

The decisive evidence is a pair inside a single database. **In PolyInfo, polymer
Td has 7 fluorinated compounds and we declared a dead end. Polymer Tg in the
same source has 909 fluorinated entries, 810 of them PFAS.** Same database, same
polymers, same technique family. **We searched the low-throughput thermal
endpoint and missed the high-throughput one by a factor of 130.**

Translation table for the absent categories:

| category | searched (wrong level) | should have searched |
|---|---|---|
| Aerospace | viscosity index, service temperature | kinematic viscosity vs T, free volume, elastomer Tg |
| Building and construction | QUV weathering hours | **UV absorption onset (HOMO–LUMO), C–F and C–C BDE** |
| Nuclear industry | radiation tolerance rating | **radiolytic stability → BDE, direct** |
| Lubricants and greases | four-ball wear scar | traction coefficient, viscosity–pressure coefficient |
| Wire and cable, Pipes | dielectric strength kV/mm, UL class | **dielectric constant, loss tangent** |
| Cook- and bakingware | "non-stick" | critical surface tension, work of adhesion |
| Flame retardants | UL 94 V-0 | limiting oxygen index, char yield, decomposition onset |
| Watchmaking | lubricant spreading and creep | surface tension, contact angle → surface energy |
| Machinery, Music instruments | wear rating | friction coefficient, surface energy |
| Metallic and ceramic surfaces, Stone | repellency grade | surface energy, water uptake |
| Pharmaceutical industry | materials compatibility | permeability, extractables → logKow and solubility |

**Building and construction and Nuclear move straight from absent to plausible
BDE and HOMO–LUMO targets under this translation.**

---

## 7. Spec-sheet route bias

Confirmed: AATCC TM 118 · TAPPI T559 · ASHRAE 34 · EPA Method 1621 ·
MIL-PRF-24385 · ASTM D4894/D4895 and AMS 3678 (PTFE standard specific gravity) ·
IPC-4103 · NFPA 262 / UL 910 · SAE AS22759 / MIL-DTL-17 · ISO 14419 ·
AFFF-inherited viscosity and drainage windows.

Unverified candidates, from reasoning rather than a document: AATCC TM 22 spray
rating · TAPPI T454 · ISO 817 · UL 94 · ASTM D2240 · ASTM D3359.

**The useful heuristic:** a test whose output is a *grade, class, rating or
pass/fail* is route-biased by default; a test whose output is a *physical
quantity with units* usually is not. That would have caught every confirmed
instance.

**But it is a heuristic, not a rule, and my stronger version of it is retired.**
I had been using "drop to the molecular level and the bias goes away."
MIL-PRF-24385 demands a **spreading coefficient against cyclohexane greater than
3** — a molecular composite of three interfacial tensions, with units — and
Solberg RF3 and Fomtec Enviro have **negative** spreading coefficients and
cannot meet it. **Molecular-level and route-biased are not mutually exclusive.**
The real test is whether the quantity encodes the incumbent's *mechanism*, and
film formation is a mechanism fluorine-free foams do not use.

**The positive template:** 40 CFR 63.342 sets chrome-plating compliance as
surface tension at or below 45 dyn/cm by stalagmometer or 35 by tensiometer.
The regulatory acceptance criterion *is* the molecular endpoint, so incumbent
and alternative are judged by the same number. This is how the others should
have been written.

---

## 8. "Perfect mechanism, no data" — the pattern explained

Four dead ends shared a shape: thermal destruction 2 compounds, deiodinase
inhibition 3–17, polymer Td 7, mitochondrial toxicity 8. Mechanistically
perfect for BDE and the redox models; empty.

**The explanation is assay throughput, not mechanism — and it is about 80 per
cent artefact of where we looked.**

Every one of those is measured one sample at a time by a destructive or
low-throughput method. Thermal destruction is a furnace run per compound. Td is
a TGA run per sample. Deiodinase inhibition is an enzyme assay nobody has
reason to run at scale. Meanwhile **every strong find is a high-throughput
measurement**: logKow (shake-flask and HPLC, run for every drug candidate ever
made), refractive index (one refractometer reading, reported for every
polymer), k(OH) (relative-rate chamber methods, a whole subfield), gas
permeability (standard membrane characterisation), Tg (a DSC trace reported for
essentially every polymer in PolyInfo).

Eight instances, all consistent, no counterexamples. **The predictor of dataset
size is assay throughput, and it swamps mechanistic proximity.**

Why it *looked* like a curse on BDE and the redox models specifically: those two
are mechanistically closest to **bond-breaking**, and bond-breaking measurements
are intrinsically destructive, slow and sample-hungry. **A search that starts
from "what does BDE explain?" is steered by construction toward the
low-throughput end of the endpoint universe. We generated our own pattern by
searching model-first.**

The PolyInfo Td/Tg pair settles it: same database, same polymers, 7 against
909, and the difference is that DSC Tg is reported as routine and TGA Td is
not. That is measurement economics, not the field's interest in fluorine.

**The real residual, worth naming:** across every dataset verified, the **C4+
perfluoroalkyl subset is of order tens, not hundreds** — logKow 25, k(OH) 23,
Hansen 6, Tg 101, OpenPoly 151, SurfPro 46, PolyOmics 9. The big headline
numbers come from fluorine-containing pharmaceutical and agrochemical space,
not from perfluoroalkyl space. **Long-chain PFAS physical-property data is
genuinely scarce everywhere**, because these compounds became interesting as
contaminants rather than as materials and nobody ran broad property campaigns
on them. The field is data-poor exactly where this platform needs it — but
uniformly so, not selectively against BDE and redox.

**A testable prediction, offered so this can be settled rather than debated:**
any newly identified mechanistically perfect endpoint for BDE or the redox
models will have n < 50 **unless it is measured spectroscopically,
chromatographically or electrochemically** — the three high-throughput
modalities. So the exceptions to hunt are **voltammetric reduction potentials
from combinatorial electrochemistry libraries** and **BDEs from
mass-spectrometric appearance-energy compilations.** If either exists at scale,
the curse dissolves.

---

## 9. Ranked: what to do next

1. **Boiling point and vapour pressure.** Unlocks six categories at once —
   Refrigerant systems, Air conditioning, Aerosol propellants, Soldering,
   Electronic industry heat-transfer fluids, foam blowing. `BP_QR.sdf`,
   `VP_QR.sdf`, `BP_2.9_update.csv` and `VP_2.9_update.csv` are **already in the
   working directory**, large and experimental, and appear nowhere in our
   catalogue. And the binding is real: boiling point is governed by
   dipole–dipole and dispersion forces, so **dipole moment is a legitimate
   direct input** — which matters, because the dipole model's support is the
   thinnest in the project and its two current homes are both under question.
   Highest value per unit effort by a wide margin.
2. **Dielectric constant.** Electronic devices, wire and cable, building and
   construction, low-k semiconductor. The strongest unexploited dipole binding,
   via Onsager–Kirkwood, with the asymmetric/symmetric split stated. No open
   fluorinated-counted dataset found yet — the widely cited Dryad deposit holds
   only structures.
3. **Polymer Tg.** 7,367 structures, 856 PFAS, 101 at C4+, and the 23 C4+
   polyacrylics are **side-chain fluorinated acrylates — the DWR textile finish
   chemistry** that Agent B named as its highest-value unfilled slot with no
   dataset. Pitch as a platform endpoint, not a DFT validation target.
4. **O₂ and CO₂ gas solubility in perfluorocarbons.** Medical utensils (blood
   substitutes, organ perfusion, endotamponade), Biotechnology. The companion
   quantity to the permeability we already have.
5. **Oil–water interfacial tension and spreading coefficient.** Fire-fighting
   foam, oil and gas, mining flotation. SurfPro supplies only the air–water half
   and only 18 fluorinated values of it.
6. **Critical surface tension and surface energy.** Seven categories, all
   currently scored on spec-sheet ratings.
7. **UV absorption onset and radiolytic stability.** Both bind HOMO–LUMO gap and
   BDE directly; both absent only because of the abstraction error.
8. **Build a polarizability model as an eighth.** Agent C's strongest single
   recommendation: it is the first-ranked descriptor of the dielectric-strength
   incumbent, the missing input for Onsager permittivity, and the missing δD of
   Hansen space. Cheap at DFT level and additive. **It converts three backlogs
   into pursues.**

---

## 10. The structural finding that belongs in the methods section

Agent C quantified what the route tagging had only hinted at. Flammability
compilations:

| source | compounds | fluorinated |
|---|---|---|
| IEC 60079-20-1 | 327 | **16** |
| NFPA 497 | 231 | **0** |
| DIPPR flash point | 870 | **4** |

Fluorinated incumbents are absent from flammability data **because they were
selected for non-flammability** — the datum was never worth measuring. The
alternatives (propane, isobutane, ammonia, HFO-1234yf) live or die on exactly
those numbers.

**So data availability mirrors the route bias perfectly.** The fluorinated
option's weak endpoints — persistence, TFA yield, GWP — are the sparse ones. The
alternative's weak endpoints — lower flammability limit, autoignition — are the
dense ones. **A platform that scores both routes on one endpoint vector will
produce a systematically flattering picture of the fluorinated option, for
reasons that have nothing to do with the chemistry.**

This is the most important thing to come out of the sweep and it should be
stated in the platform's methods, not buried.

A matching recommendation from Agent A: a route tag of BOTH / PFAS-ROUTE /
PFAS-FREE-ROUTE does not capture the asymmetry. The chart needs **a required
field naming the incumbent's criterion and the alternative's criterion wherever
they differ** — creep against friction, compression set against fuel swell,
acid strength against line-edge roughness, surface energy against melt range.

---

## 11. The one real gap

**The Glüge SI.** Two workbooks — `Supplement_2.xlsm` (9.2 MB) and
`Supplement_3.xlsm` — holding the PFAS-to-use-category mapping for the 1,400+
substances.

**What it would settle:** the denominator could be **compound-weighted instead
of unweighted.** As it stands, 15 of 64 treats "Fingerprint development" and
"Semiconductor industry" as equal, which is plainly wrong for prioritisation.
It would also resolve the 81-against-87 subcategory discrepancy and make a
subcategory fraction reportable.

Attempted from this machine today. **PMC returned 1,817-byte error pages** (it
serves proof-of-work and reCAPTCHA to non-browser clients) and **RSC closed the
connection.** This needs a real browser session, not another script.

Still open besides: ThermoML is downloaded (189,433,115 bytes, matching the
NIST record exactly) but **not yet swept for fluorine**; the NRL fluorine-free
foam supplementary file; ECHA Annex XV Table 2 verbatim; the nine DOIs behind
SurfPro's fluorinated CMC values; and the Hansen δP provenance question, which
cannot be resolved from the file.
