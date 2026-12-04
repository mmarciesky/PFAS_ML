# Branch summaries — Agent A (fluoropolymers) and Agent B (surfactants)

Returned 2026-11-25. Agent C (fluids/energy) and the coverage manager still out.

---

## The denominator, now that two branches have built one

| Branch | N (use subcategories) | Covered | Source |
|---|---|---|---|
| **A — fluoropolymers and high-performance materials** | **77**, under 16 top-level categories | **56** | Glüge et al. 2020 SI, read directly in three offset passes (sections 1.1–1.18, 2.4–2.43) |
| **B — surfactants and surface treatment** | **79 named uses in 23 categories, ±6** | 18 full, 2 thin, 3 not covered | Glüge full text via PMC; **SI unreachable**, so the integer is soft |

Glüge's own headline is **>200 uses in 64 use categories** (20 industry branches plus 44 other
use categories). Two branches therefore account for roughly 150 of the named uses between
them, which is the first honest statement of scale this project has had.

**Agent B's caveat on its own integer is worth keeping.** Two passes over the same page
returned different subcategory counts (Coatings 3 vs 8; Leather 4 vs 5), and the paper's own
Table 1 sums to 80 where its text says 86. The discrepancy is in the source. Freezing the
integer needs `NIHMS1650485-supplement-Supplement_2.xlsm` (9.2 MB) and `Supplement_3.xlsm`,
neither reachable from the agent's session. **Both are reachable from Nate's machine and
should be pulled before any coverage fraction is quoted outside this project.**

### A gap in the regulatory denominator that matters

ECHA's universal restriction dossier organises uses by sector rather than category, and
**ECHA states explicitly that industrial and chemical-industry uses, sealing applications,
pulp and paper, military and defence, and laboratory equipment are *not addressed* in the
Annex XV report.** Four of those five sit in Agent A's branch. So **seals and gaskets — the
single largest fluoroelastomer tonnage use — are absent from the regulatory enumeration
altogether.** The ECHA sector list must not be used as the coverage baseline. Glüge is the
baseline; ECHA is a cross-check that is narrower by construction.

Agent B could not retrieve a sector-organised ECHA count at all and says so: its denominator
rests on Glüge alone, and it asks not to be credited with an ECHA-grounded figure.

---

## New verified data

### Glass transition temperature — and the qualification the raw count hides

Agent A's headline was **PolyMetriX curated Tg: 7,367 unique polymers, 967 fluorinated, 905
with ≥3 F, experimental, CC BY 4.0, nine source compilations** — the largest fluorinated
experimental polymer-property count in the project outside refractive index. The agent could
not reach the full Zenodo release (record 15210035) carrying per-row provenance, only the
stripped `smiles` + `Tg_K` copy.

**Pulled from Nate's machine and inspected. The count is right and the reading needs three
qualifications.**

| | |
|---|---|
| Rows / unique PSMILES | 7,367 / 7,367 |
| Fluorinated | **967** (905 with ≥3 F) |
| Fluorinated Tg range | 155.2 – 729.2 K, median 484.2 K |
| Licence | **CC BY 4.0**, confirmed from the Zenodo record |

**First: 96 per cent of the fluorinated values are single uncorroborated points.**
`meta.num_of_points` for the fluorinated subset is 1 for **927** of 967, 2 for 27, 3 for 8,
4 for 4, 5 for 1. And `meta.reliability` maps onto that exactly — black = 1 point, yellow = 2,
gold = 3 or more. So the reliability tier is not a quality judgement about the measurement; it
is a statement of whether the value can be cross-checked at all. **927 fluorinated values
cannot be.**

**Second: 905 of the 967 come from one upstream compilation, `GREA`.** The remainder are Qiu
58, Schrodinger 2, Xie 2. The nine "independent source compilations" are real for the dataset
as a whole; for the fluorinated subset the provenance chain runs through a single upstream
source whose own per-value citations are not carried in this file. Any claim of independent
replication across the fluorinated subset would be wrong.

**Third, and the most consequential: the fluorinated subset is not chemically what the branch
needs.** By `meta.polymer_class`:

| class | fluorinated |
|---|---|
| **Polyimides** | **418** |
| Polyoxides / ethers / acetals | 197 |
| Polyacrylics | 68 |
| Other class | 53 |
| Polyesters | 35 |
| **Polyhalo-olefins** | **30** |
| Polysiloxanes | 28 | 
| Polystyrenes 24 · Polyamides 19 · Polyvinyls 16 · Polyphenylenes 15 · Polyurethanes 10 · Polyphosphazenes 9 · Polycarbonates 7 · Polysulfides 4 · Polydienes 3 · Polyanhydrides 1 | |

**Forty-three per cent of the fluorinated Tg data is fluorinated polyimides**, where the
fluorine sits on a hexafluoroisopropylidene bridge or an aryl substituent. **Only 30 entries
are polyhalo-olefins** — the PTFE, PVDF, FEP, PFA, PCTFE backbone class that the
fluoropolymer branch is actually about, and all 30 are GREA/black single points.

So the verdict splits. For **fluorinated aromatic polyimides** this is a genuinely rich,
coherent, 418-structure set and the best polymer-property resource the project has found for
any single chemical family. For **fluoropolymer backbones** it is 30 compounds, which is a
sanity-check set, not a training set.

**One gain worth having: the first measurable Tg noise floor in the project.** The 40
multi-point entries give a mean within-compound standard deviation of **9.93 K**, median
6.42 K, implying an **irreducible MAE of about 7.9 K**. Against a fluorinated Tg range of
155–729 K that floor is not the binding constraint — chemical diversity is.

### Polymer electronic and transport properties (polyVERSE, all VERIFIED by the agent)

| dataset | rows | unique polymers | fluorinated | ≥3 F | provenance |
|---|---|---|---|---|---|
| Gas permeability / solubility / diffusivity | 7,826 | 1,192 | **249** | 233 | mixed, **tagged per row** via `source` and `_exp_`/`_sim_` names |
| Chain bandgap | 4,209 | 4,209 | **282** | 236 | DFT |
| Charge-injection barrier | 1,826 | 1,826 | **190** | 156 | DFT |
| Solvent diffusivity / sorption | 3,044 | 154 | 31 | 29 | mixed, per-row exp/sim flags |
| Cohesive energy density | 294 | 294 | 43 | 39 | MD / computed |
| Atomization enthalpy | 390 | 390 | 54 | 52 | DFT |
| Crystal bandgap | 236 | 236 | 35 | 32 | DFT |
| Electron affinity / ionisation energy | 368 / 370 | 368 / 370 | **51 / 51** | 49 / 49 | **DFT** |
| Melt viscosity | 1,959 | **89** | 12 | 10 | experimental |
| Anion-exchange membranes | 600 | 199 | 25 | 23 | experimental, **121 papers, DOI per row** |
| Conductivity / water uptake / swelling | 1,018 | **50** | 5 | 4 | experimental |
| Electrical conductivity | 398 | 226 | 7 | 4 | experimental |
| Flory–Huggins χ | 1,586 | 58 | **0** | 0 | experimental |

Licence is the **GTRC General Public Use Licence — not an open licence**: non-commercial, and
redistribution must be free and under the same terms. That matters if the platform ever
becomes commercial.

**A correction to our own records.** We have "OpenPoly: IP and EA 51 fluorinated each,
*experimental*." The identical counts appear in polyVERSE (EA 368 rows / 51 F; IP 370 / 51 F)
and **both polyVERSE and PolyBench26 describe them as DFT.** Our "experimental" label is
almost certainly wrong. If those entries are being used as experimental anchors anywhere, that
needs fixing — a DFT value cannot validate a DFT-trained model.

### Per-penetrant gas transport, fluorinated unique polymers

| | O₂ | N₂ | CO₂ | CH₄ | H₂ | He | H₂O |
|---|---|---|---|---|---|---|---|
| Permeability, experimental | 206 | 205 | 195 | 188 | 135 | 100 | **1** |
| Diffusivity, experimental | 28 | 30 | 28 | 28 | 14 | 7 | 5 |
| Solubility, experimental | 25 | 25 | 24 | 24 | 10 | 6 | 1 |
| Permeability, simulated | 35 | 32 | 25 | 28 | – | – | – |

This confirms and sharpens the earlier "96–205 fluorinated per gas."

**And it produces the sweep's most consequential negative: water-vapour transport in
fluorinated polymers is ungrounded. One fluorinated polymer with experimental P(H₂O); five
with D(H₂O).** WVTR is the deciding specification for PCTFE blister packaging, PV backsheets,
encapsulants and breathable membranes — four use categories across two branches resting on a
single data point. Any route-neutral moisture-barrier comparison is impossible today.

### Surfactant properties (SurfPro, all VERIFIED by Agent B)

| property | values | distinct compounds | fluorinated |
|---|---|---|---|
| rows / distinct SMILES | 1,503 | 1,503 | **51** (50 with CF₃ or ≥5 F) |
| CMC / pCMC | 1,359 | 1,359 | **50** |
| γ at CMC | 932 | 932 | 18 |
| Γmax | 700 | 700 | 18 |
| A_min | 679 | 679 | 18 |
| Π_CMC | 707 | 707 | 6 |
| pC20 | 636 | 636 | 6 |

Licence **CC BY-NC-SA 4.0** — non-commercial and share-alike. Fluorinated subset: 21
non-ionic, 18 anionic, 4 cationic, 4 gemini cationic, 4 mixtures, across **9 distinct
reference DOIs**.

**Three flags on it, all from the agent, all worth keeping.**

1. **The repo's 1,503 does not match the paper's 1,624.** Use the file, cite the file.
2. **`surfpro_imputed.csv` (1,476 rows, 47 F) silently mixes measured and GNN-imputed values**
   with no flag column — only an ensemble spread. The same failure mode as the EPA receptor
   sets. Never train on it.
3. **The fluorinated subset's own provenance is partly computational and untagged.** Of the 9
   DOIs behind the fluorinated CMC values, four are modelling papers — *Computers & Chemical
   Engineering*, *JCIM*, *I&EC Research*, *J. Chem. Phys.* The file has a DOI column but **no
   measured/derived/computed column**, so a QSPR estimate and a tensiometer reading are
   indistinguishable. Those 9 sources must be opened one at a time before the 50 fluorinated
   CMCs are used. The agent calls this the single most likely false positive in its branch and
   I agree.

**Composition skew worth knowing:** the file is dominated by gemini cationics (561) and
cationics (337); anionic is 233 and non-ionic 182. Most PFAS surfactants of interest are
anionic. The applicability domain is not centred where we need it.

**NIST NSRDS-NBS 36** (Mukerjee & Mysels 1971, public domain) is the better provenance story
and the worse format: **~4,700 CMC values, 720 compounds, 333 references** — note the 6.5:1
record-to-compound ratio — with **a method code and a provenance code on every value** (about
68 % read from tables or text, the rest from graphs, kinks, equations or private
correspondence). 71 determination methods distinguished. It is a scanned-era PDF needing
digitisation, and the perfluoro compounds are distributed through the structural index by
carbon number rather than collected, so the fluorinated total is **unknown**.

**Hansen parameters**: HSPiPy `db.csv`, 249 solvents, **MIT licence**, 11 fluorine-containing.
Smaller than the 63–67-fluorinated MIT set already on hand, so a cross-check rather than a
replacement.

### A record-count trap caught, and a worked example for the file

**OMersBench / OPoly26**: 82,990 records with Cp, Rg, density and refractive index — but
**only 2,168 distinct monomer SMILES, 594 fluorinated, 238 with ≥3 F.** 65,221 records are
alternating copolymers and 10,379 random. Anyone quoting "35,628 copolymer refractive-index
points" as chemical diversity is wrong by about thirtyfold. Worse, `DP` is 1–3 for 42,000 of
the 83,000 records, with vacuum MD boxes of two chains at roughly 150 atoms. **A density or a
refractive index from a vacuum trimer is not the polymer property.** Do not use this set.
PolyOmics (5,730 rows / 3,995 unique fluorinated) remains far better for refractive index.

And the purest instance yet, from Agent B: a 2023 *Scientific Reports* paper reporting
**390 data points for surfactant–hydrocarbon interfacial tension — which are 5 distinct
surfactants** × 9 n-alkanes × temperature × concentration, **zero fluorinated**, with inputs
of HLB and phase-inversion temperature rather than structure, data "available on reasonable
request", and a reported R² of 0.9939. That is an interpolation table, not a
structure–property model. Logged as the canonical worked example.

---

## Where the seven models actually land

### The strongest fits found in these two branches

**Intrinsic dielectric breakdown, via chain bandgap and charge-injection barrier.** The
published incumbent (Kamal et al., *J. Chem. Phys.* **154**, 174906, 2021) uses **exactly
these two quantities as its ML targets** for high-voltage insulators. So the HOMO–LUMO gap
model is DIRECT — same quantity class — and the oxidation and reduction potential models are
DIRECT for the hole and electron injection barriers, which are electrode-referenced IP and EA.
**Three of the seven models land on one endpoint with first-principles justification and
verified fluorinated data** (282 and 190 fluorinated). Best-supported pursue in Agent A's
branch. Note the split: this holds for *intrinsic* breakdown. Measured kV/mm is
Weibull-distributed over defects and scales with thickness — artefact-dominated, not
molecular.

**Oxidative survival of a chrome-plating fume suppressant → the oxidation potential model.**
The acceptance question is literally "is this molecule oxidised by Cr(VI) at 50–60 °C."
The best fit for the project's most orphaned model. Caveat the agent states honestly: an
isolated-molecule potential in implicit solvent will not capture 60 °C, high ionic strength or
surface catalysis, so it is a screen rather than a pass/fail.

**UF₆ and elemental-fluorine service compatibility, re-posed as a BDE threshold.** The
operative industry rule is "fully fluorinated, no C–H bonds." That is a crude binarisation of
"C–H BDE below the fluorine-abstraction threshold." **The 748 C–H rows across 242 parents —
the subset we have been treating as the model's thin spot — are precisely the rows that matter
here.** This endpoint justifies that subset rather than being weakened by it. It replaces a
binary expert rule with a continuous first-principles screen.

**Hydrolytic stability.** BDE DIRECT, and the match to the model's training design is unusually
close: C–O 1,275 rows, O–S and C–N present, **Water as a solvent, and both protonated and
deprotonated forms**. That is the hydrolysis problem as trained.

**Extractables and leachables from fluoropolymer tubing and medical devices.** logKow and
logKaw DIRECT — a simulant/polymer partition *is* a logK — and this is the one place where
**the neutral-species-only limitation stops being a limitation**, because the extractables of
concern are neutral oligomers and processing residues rather than anionic acids. Best fit for
the two partition models in either branch.

**Hansen δP from the dipole model**, for coatings, pressure-sensitive adhesives and pigment
dispersants. Definitionally DIRECT, since δP² ∝ μ²/V in Hansen's own construction, and one
model lights up δP, R_a, cohesive energy density and Hildebrand δ across three applications.

### The dipole model's problem, now with a second and third instance

Agent B attaches a caveat to δP that should be recorded as a project-level rule: **6 of the 11
fluorinated entries in the verified Hansen set have δP exactly 0.0** — the symmetric
perfluoroalkanes. The relation is *consistent* there, unlike the radiative-efficiency case
where zero dipole coexisted with large absorption. But it is **unfalsifiable** there: the
fluorinated validation data sit almost entirely at the degenerate point. **DIRECT, but not yet
validated on fluorinated polar species**, and it cannot be until a fluorinated HSP set with
non-zero δP exists.

Agent A found the same structure twice more in dielectrics:

- **PTFE's repeat unit, –CF₂–CF₂–, has zero net dipole by symmetry**, as do the CF₂ runs in
  FEP. For those materials ε′ ≈ ε_∞ and is purely electronic, so the dipole model contributes
  **NONE**, not DIRECT. It earns DIRECT only for the asymmetric fluoropolymers — PVDF, PVF,
  ECTFE, THV, fluorinated polyimides — where the C–F dipole is uncompensated. The claim must
  be stated as **"DIRECT for asymmetric repeat units; NONE for symmetric perfluorinated
  backbones"**, and symmetric perfluorinated backbones are the branch's core materials.
- **PVDF's piezoelectric d₃₃** is where the dipole model looks perfect and is not. The
  repeat-unit dipole is necessary but the response requires β-phase crystallinity and poling
  alignment; **amorphous PVDF with the same repeat unit has d₃₃ ≈ 0.** A repeat-unit model
  cannot see phase.

**Three independent instances of the same failure — symmetry or morphology defeating a dipole
argument — make this a standing rule, not a case-by-case catch.** Any dipole claim in this
project now has to state what happens at the symmetric limit before it is accepted.

### And a lopsidedness worth saying out loud

Across Agent A's branch, BDE, HOMO–LUMO gap, oxidation potential and reduction potential land
directly on genuinely important endpoints: thermal degradation onset, hydrolytic stability,
fluorine-service compatibility, intrinsic breakdown, battery stability window. **logKow and
logKaw land directly on exactly two things — extractables and neutral heat-transfer-fluid
volatility — but land there cleanly.** Dipole moment, once symmetry is honoured, lands
directly on almost nothing in that branch.

---

## Pushbacks accepted

**Surface energy is a low-value endpoint for fluoropolymers specifically.** Perfluorinated
surfaces converge on 18–20 mN/m regardless of backbone — PTFE, FEP, PFA and PVDF-HFP all land
in a narrow band, because the surface is a layer of CF₂ and CF₃ in every case. **The dynamic
range across candidate fluoropolymers is smaller than the measurement scatter.** The variable
that discriminates is surface CF₃ density and crystalline packing, which is morphology and
invisible to a SMILES. Surface energy earns its keep in the *textiles and coatings* branch,
where the comparison is fluorocarbon against silicone against wax and the range is 18 → 35
mN/m. Backlog, not flagship.

**Loss tangent is unmodelable in principle from a repeat unit.** Measured tan δ at 10 GHz is
dominated by adsorbed moisture (the largest single term), **ionic residues from the
polymerisation surfactant**, crystallinity and spherulite size, filler and coupling agent, and
electrode effects. The intrinsic repeat-unit dipolar loss is a minority contributor in exactly
the materials of interest.

**Ion-exchange capacity should never be a target.** IEC in meq/g is 1000 divided by equivalent
weight — arithmetic from the repeat unit. An ML model for it is an ML model of division. It
belongs in the platform as a computed descriptor feeding other models.

**SurfPro's six properties are about three independent measurements.** Π_CMC = γ_water − γ_cmc
is an affine transform of γ_cmc; A_min = 1/(N_A·Γmax) is an exact reciprocal of Γmax; and
Γmax and pC20 both come from fitting the same surface-tension isotherm as γ_cmc. The
non-null counts corroborate the algebra — Γmax 700 against A_min 679. So a "six-property
multi-task model" on SurfPro has roughly three real measurements wearing six names, and its
multi-task gains are partly a model learning its own input's arithmetic. **Train on CMC and
γ_cmc; derive the rest; do not count them as coverage.**

**Foam half-life, foamability, drainage rate and bubble coarsening should be dropped as
SMILES-level targets** despite being on the brief. They are measured per *product* at a fixed
nozzle, never per molecule — there is no denominator of molecules to build on. Keep them as
the validation layer for a candidate that passes the molecular screen. Same ruling for
emulsion stability, zeta potential and formulated rheology.

**The "contact angle is structure-insensitive" ruling was half wrong and is now split.** On a
finished textile the available quantity is a spray rating or an oil-repellency grade —
categorical, and dead. On a *defined polymer surface* there are real numbers: equilibrium,
advancing and retreating angles plus hysteresis, for 117 polymers, each a mean with a standard
deviation and a sample count. **Since the models work on polymer repeat units, the
polymer-surface form of the endpoint is the one that matches the inputs, and it is alive.**
The blockers are N ≈ 117 and a commercial-use licence restriction, not structure-insensitivity.
Record as **"categorical on textiles, numeric on polymers."**

### And one pushback that corrects my own framework

I have been using "drop to the molecular level and the spec-sheet bias goes away" as a
shortcut. **It is wrong, and Agent B has a verified counterexample.** MIL-PRF-24385 requires a
**spreading coefficient against cyclohexane greater than 3** — which is a molecular-level
composite of three interfacial tensions, not a performance grade. And Solberg RF3 and Fomtec
Enviro, two fluorine-free foams, have **negative spreading coefficients** and cannot meet it.
So the criterion is simultaneously molecular *and* route-biased by construction.

**Molecular-level and route-biased are not mutually exclusive.** The heuristic is retired. The
test for route bias is whether the quantity encodes the incumbent's *mechanism*, not what
level of abstraction it sits at — and film formation is a mechanism that fluorine-free foams
simply do not use.

---

## Spec-sheet route bias — eight new instances

Adding to AATCC TM 118, TAPPI T559, ASHRAE 34 and EPA Method 1621:

1. **ASTM D4894/D4895 standard specific gravity for PTFE resins.** SSG is the acceptance
   parameter because, for PTFE specifically, it proxies molecular weight. It is **meaningless
   for any non-PTFE material** and cannot be measured comparably. The purest case found: a
   PFAS-free candidate cannot be graded on the incumbent's primary acceptance number at all.
   **AMS 3678** for moulded PTFE parts has the same construction.
2. **IPC-4103 high-frequency laminate Dk/Df windows** (≈2.2–2.6) were drawn around PTFE
   laminate performance. A ceramic-filled hydrocarbon alternative must hit a PTFE-shaped
   window rather than a function-derived one.
3. **NFPA 262 / UL 910 plenum cable flame-and-smoke limits** were set when FEP was effectively
   the only compliant jacket. FEP passes by halogen flame-quenching; an alternative must pass
   by char formation. One pass/fail label, two unrelated mechanisms — and the label is
   categorical.
4. **SAE AS22759 / MIL-DTL-17 wire specs** set insulation wall thickness and temperature class
   from PTFE and FEP capability, so an alternative is penalised on wall thickness for reaching
   the same dielectric performance by a different route.
5. **ISO 14419** is the ISO twin of AATCC TM 118 and shares its construction — a graded series
   of hydrocarbon oils of decreasing surface tension. **A hydrocarbon-wax or paraffin
   alternative is being asked to repel its own chemical class.** Not an independent check.
6. **MIL-PRF-24385's spreading-coefficient clause** — see above. Verified with numbers.
7. **Viscosity, expansion-ratio and 25 %-drainage windows inherited from AFFF practice.**
   Verified numbers: concentrate viscosity at 1 s⁻¹ is **3.52 cP for AFFF-1 but 26,320 cP for
   Solberg RF3 and 16,120 cP for Fomtec Enviro.** Any spec clause carrying a window from
   fluorinated-foam practice is route-biased even though viscosity itself is route-neutral.
   This flags a *clause type*, not one standard.
8. **TAPPI T559's mechanism, spelled out so it can be defended:** the kit test scores
   resistance to a graded castor-oil/toluene/heptane series, which probes penetration driven
   by *low surface energy of the barrier* — the fluorochemical mechanism. Clay-coated, PVOH,
   biopolymer and chromatogeny barriers work by **tortuosity and film continuity**, so they can
   give excellent real grease barrier in service and still score badly. The route-neutral
   substitute is a continuous **grease permeation rate**, which nobody appears to have compiled.

### The one positive case — and the template

**40 CFR 63.342**, the chromium electroplating and anodizing NESHAP, sets compliance as
**surface tension ≤ 45 dyn/cm by stalagmometer or ≤ 35 dyn/cm by tensiometer.** This is the
one application in either branch where **the regulatory acceptance criterion is already the
molecular endpoint**, so incumbent and alternative are judged by the same number. It should be
held up as the template for how the other specifications ought to be written.

Agent B adds an argued, unverified caveat even here: the dual limit is not a unit conversion.
A stalagmometer drop-weight measurement is made on a freshly formed interface and is therefore
semi-dynamic, while the tensiometer limit is effectively equilibrium. Fluorosurfactants adsorb
fast. A higher-molecular-weight hydrocarbon or silicone suppressant could satisfy the
equilibrium limit and fail the stalagmometer one with no difference in steady-state
performance — in which case the dual number hides a dynamic-surface-tension route bias. Worth
checking against the Method 306B text.

---

## Where an alternative is judged by a different criterion than the incumbent

The asymmetry that will mislead the platform if it is not made explicit:

- **Creep against friction.** PTFE is never specified on creep resistance — designers assume
  cold flow and add backup rings. PEEK and UHMWPE, the PFAS-free replacements, *are* specified
  on creep. Compare them on creep and PTFE looks unacceptable; compare them on coefficient of
  friction and PEEK looks unacceptable. **Neither comparison is fair and the platform must show
  both.**
- **Compression set against fuel swell.** Silicone is judged on compression set,
  fluoroelastomer on fuel and solvent swell. Each is near-perfect on the other's criterion.
- **Photoacid generators.** The fluorinated PAG is judged on acid strength; the non-PFAS PAG is
  judged on line-edge roughness — a performance endpoint — because it cannot reach the acid
  strength at all. **There is no shared molecular criterion.**
- **Piezoelectrics.** PVDF is judged on d₃₃ and flexibility; PZT and AlN on d₃₃ and
  brittleness and lead content. The shared number hides incomparable failure modes.
- **Ski wax.** Fluorinated glide waxes were selected on water and dirt repellency at the ski
  base — a surface-energy argument. Hydrocarbon waxes are selected on melt range and hardness
  matched to snow temperature — a bulk-thermal argument. **No shared number at all.**
- **Firefighting foams.** Film formation itself. The incumbent's mechanism is the spec.

**Agent A's recommendation, which I think should be adopted:** a route tag of
BOTH / PFAS-ROUTE / PFAS-FREE-ROUTE does not capture this. The chart needs **a required
free-text field naming the incumbent's criterion and the alternative's criterion wherever they
differ.**

**And the model to imitate:** heat-transfer fluids for device test. Boiling point, latent heat,
liquid dielectric strength, viscosity and GWP form the cleanest genuinely symmetric comparison
found in either branch.

---

## Dead ends, with reasons

**Agent A:** loss tangent (not molecular as measured). Ion-exchange capacity (arithmetic).
Water-vapour transmission (1 fluorinated polymer). Melt viscosity (89 polymers, 12 fluorinated
— and PTFE, the flagship incumbent, is not melt-processable, so the endpoint is not even
defined for it). Proton conductivity and AEM water uptake — **two independent datasets now
show 40–380× record-to-compound inflation; settled, stop spending agent time on it.** ePTFE
node-fibril microstructure, water entry pressure, radial compliance (microstructural, created
by stretching, invisible to a repeat unit). Friction and wear (counterface, load, PV, filler).
Measured dielectric breakdown in kV/mm. UL RTI continuous-use rating (ordinal regulatory
category).

**Agent B:** oil repellency grade and the TAPPI kit test (categorical *and* route-biased — two
independent disqualifications). Foam half-life, foamability, drainage, bubble coarsening.
Emulsion stability, zeta potential, formulated rheology. Fire extinction time. Packing
parameter. HLB (already a group-contribution quantity; modelling an additive quantity adds
nothing). **Krafft point** — the endpoint matters, since a fluorine-free replacement that is
insoluble below 25 °C is unusable in a cold-weather foam or a winter plating shop, but no
compiled dataset exists and the physics is hydrated-crystal lattice energy against
micellisation free energy, outside all seven models. Ski-wax glide friction (the governing
variable is the snow). Surface tension gradient and Marangoni driving force as per-molecule
targets.

### The highest-value unfilled slot in Agent B's branch

**Perfluoroalkyl side-chain crystallinity and side-chain melting transition.** This is the
actual mechanism behind the C8→C6 substitution failure: side chains of C8 and above
crystallise and orient CF₃ groups outward; C6 does not. It is the one endpoint that *explains*
why the regulatory substitution degraded performance. No dataset exists — patent and
single-paper literature only — and crystal packing is outside all seven models. PFAS-route
only. Backlog, but worth naming because it is the question the textile industry actually has.

---

## Retrieval queue — reachable from Nate's machine, blocked from the agents

In priority order:

1. **The NRL fluorine-free foam database.** Bibliographically verified: Hinnant, Sudol,
   Cramer, Moore, Brown, Bunton, Davis, Snow & Ananth, *"Database of Surfactant Structure and
   Properties to Aid in the Development of Fluorine-Free, Fire-Suppressing Surfactants and
   Foams"*, **ACS Omega 10(37), 42270–42281, 9 Sep 2025**, from NRL Chemistry Division with
   ERDC and NAWC China Lake. **The title alone makes it the most on-target artefact in the
   project** — a structure-plus-property database built expressly to compare fluorinated
   incumbents against fluorine-free candidates. ACS Omega is fully open access. File:
   `pubs.acs.org/doi/suppl/10.1021/acsomega.5c01726/suppl_file/ao5c01726_si_002.xlsx`.
   **Nobody writes down what it contains until someone opens it.**
2. **Glüge's two SI workbooks** — `NIHMS1650485-supplement-Supplement_2.xlsm` (9.2 MB) and
   `Supplement_3.xlsm`. These freeze the denominator integer, which currently carries a ±6.
3. **Open Polymer Challenge `train.csv`** (Kaggle-only). Labels are FFV 7,030 · Tc 737 ·
   Rg 614 · density 613 · Tg 511, all MD-simulated. The *structure* list is verified 10.4 %
   fluorinated (1,376 of 13,272), so **FFV could hold ≈730 fluorinated entries** — which would
   make it the second-strongest fluorinated polymer property set in the project. Unverified,
   and **the licence is not stated anywhere**, which is a real obstacle.
4. **An open polymer dielectric dataset with fluorinated counts.** This is the biggest
   substantive hole in Agent A's branch — ε′ decides wire and cable, PCB laminate, capacitors
   and low-k. The widely cited Dryad deposit turns out to contain **only structures**: 714 KB
   of CIFs, no property table, verified by opening the file list. Khazana and Polymer Genome
   are web-query only. The Mendeley set is 86 polymers with unstated provenance.
5. **The nine DOIs behind SurfPro's fluorinated CMC values**, to separate measurement from
   QSPR estimate. Four are modelling papers.
6. OECD's food-packaging PFAS-alternatives report · Swiss FOEN ski-wax report · EN 1568 ·
   EPA Method 306B · Walters & Lyon's LOI and heat-release table (FAA DOT/FAA/AR-01/31) ·
   NASA outgassing database · MISSE atomic-oxygen flight data.

**Note on the agents' own suggestion.** Both asked for `zenodo.org` and `pubs.acs.org` to be
added to a network allowlist. That is not necessary and should not be done on an agent's
request: Nate's machine already reaches every one of these hosts, and that asymmetry is how
every blocked item in this project has been closed. The Zenodo pull above took forty seconds.

---

## Open boundary questions for the manager

1. **Fluorinated APIs** — Agent A judged them out of scope for a materials branch, on the
   grounds that they are a different SAR problem and a different data world. Confirm or assign.
2. **Heat-transfer fluids and etchant GWP** — Glüge files them under Electronics and
   Semiconductors, so Agent A's branch, but the modelling is fluids work. They are also the
   cleanest route-neutral comparison in that branch, so they must not be dropped at a seam.
3. **Pesticide adjuvants, PFPE lubricants and surfactant soil flushing** — Agent B left all
   three largely uncovered assuming they belong to siblings, and notes this is the main thing
   that could make its 18-of-23 look generous.
4. **Does a DIRECT claim survive being unfalsifiable on the relevant subset?** The δP ← dipole
   link is definitionally sound but the fluorinated validation data are degenerate at δP = 0.
   If the project's convention requires demonstrated validation for DIRECT, it becomes
   INDIRECT. **My view: keep DIRECT with the validation gap stated on the face of it, because
   the definitional argument is not in doubt — what is missing is a test, and recording it as
   INDIRECT would lose the distinction between "weakly argued" and "well argued but untested."**
5. **Licence policy, and it is urgent.** SurfPro is CC BY-NC-SA 4.0, polyVERSE is under the
   non-commercial GTRC licence, and the polymer surface tables bar commercial reproduction. If
   the platform is or may become commercial, **three of the largest datasets in these two
   branches are compromised**, and NSRDS-36 — public domain, but a 1971 scan needing
   digitisation — becomes the critical path. This needs deciding before digitisation effort is
   spent.
6. **Build once:** γ_cmc, CMC, Hansen parameters and surface free energy will be claimed by
   whichever branch covers coatings-adjacent and polymer-processing uses. Protein sorption has
   already been handed from Agent B to toxicology.
