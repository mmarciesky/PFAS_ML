# Standing rules for all agents

Set by Nate 2026-11-25. These override anything in an earlier brief. Every new
agent brief embeds this file verbatim.

---

## −2. RULE 9 — CATALOGUE, DO NOT DOWNLOAD

Set by Nate 2026-11-25, after three rounds in which agents and the main session pulled
down ThermoML archives, polyVERSE clones, 100 MB of JPCRD PDFs, supplementary workbooks
and a dozen CSVs.

**Do not download datasets. Record what is in them.**

What a finding looks like from now on: **the exact direct file URL · licence · size ·
record / compound / reference counts · the column list · provenance structure (per-row or
dataset-level, and which column carries it) · fluorinated count and fluorine density if
stated · and what query would have to be run to get the rest.** That is the deliverable.
A copy of the file is not.

**Permitted, because it costs nothing:**
- Reading a landing page, paper, README, data dictionary or API schema to extract counts
  and column names.
- Parsing a file **already on disk** — anything previously fetched is fair game and should
  be mined properly rather than re-fetched.
- A HEAD request or an API metadata call that returns sizes and field names without the
  payload.

**Not permitted without Nate asking:**
- Pulling a dataset, archive, repository clone or supplementary workbook.
- Fetching a large PDF when the counts can be read off an abstract, a table listing or a
  data-availability statement.

**Why this is not a loss.** Three rounds established that the binding constraint is almost
never possession of a file — it is knowing which file, what is in it, and whether its
provenance survives inspection. The two biggest results of round 3 came from **reading a
paper's own description** of a workbook and from **parsing a file already on disk.** The
single most expensive download of the project, a 2.7 GB repository clone, produced counts
that a column listing would have given.

**When a count genuinely cannot be had without the bytes, say so, name the URL, and state
the one query that would settle it.** That is a complete answer. Leave the fetch to Nate.

---

## −1. THE METHOD — the four questions, and no endpoint is named before them

Set by Nate after the first sweep declared about twenty use categories dead.
Most of those verdicts were wrong, and they were wrong for one reason: **the
agents asked "is there a dataset for endpoint X?" with X guessed up front.**
That is backwards. The chain below *generates* the endpoint instead of assuming
it, and it must be written out for every use category and sub-use before any
endpoint is named.

**Q1. What does PFAS actually do there?** The specific material in the specific
part. Not "textiles" — "the side-chain fluorinated acrylate on the outer shell
fabric". Not "lubricant" — "PTFE in the valve oil, and separately PTFE in the
key bushing".

**Q2. Why is it used — what physical property makes it work?** This is the
question that generates the endpoint, and it is where the first sweep failed.
Push past the first answer. "Low friction" and "low surface tension" are usually
only half the reason.

**Q3. What replaces it there, if anything?** Commercial, patented or
hypothetical, with products and suppliers named.

**Q4. Why does the replacement work, or why does it fail?** This is the second
endpoint generator, and it is frequently a *different* property from Q2. The
incumbent and the alternative often succeed by different mechanisms, so there
are two endpoints, not one.

### Three worked examples, so the standard is unambiguous

**Music instruments — previously DEAD, "collapses to friction and play-feel".**
Q1: PTFE on wound guitar strings, in piano action centre-pin bushings, in valve
oils, on woodwind tenon joints. Q2: on a coated string the real function is
**keeping sweat and skin oil out of the windings** so the string stays bright;
in a bushing it is **excluding humidity from the felt**. Neither is friction.
Q4: uncoated strings go dead faster — the failure is **oil uptake rate**.
**Endpoint: oil and water sorption into a wound or felted structure.** Molecular,
and there is data for it.

**Stone, concrete and tile — previously DEAD, "capillary absorption is
substrate-dominated".** True of the *performance* number and irrelevant to the
molecular one. Q2: the fluorinated impregnant lowers surface energy inside the
pore so capillary rise is suppressed. Q4: silane and siloxane replacements work
**differently** — they react with surface silanols and build a covalently
anchored layer, and some work by narrowing the pore. **Two endpoints: the
surface energy the cured film imparts to the pore wall, and for the silane route
the hydrolysis and condensation kinetics.** Neither was searched.

**Mining — previously DEAD, "no molecular dataset of any kind".** Q2: the
fluorosurfactant lowers surface tension in copper electrowinning and cyanide
leaching **and survives hot sulfuric acid and cyanide**. Q4: hydrocarbon
alternatives reach the surface tension and then **degrade in the bath**.
**Endpoint: oxidative stability in a strong oxidant** — the same criterion the
same sweep called the best model fit in the electroplating branch. **Mining and
electroplating share an endpoint and one of them was declared dead.**

### The distinction the first sweep collapsed

**"Not an endpoint", "not a repeat-unit property", and "not a property of a
structure at all" are three different verdicts.**

Friction and wear were killed as not endpoints. But PTFE lubricates by
**lamellar crystal slip and transfer-film formation** — structural, just not
visible to a SMILES. The honest verdict is *dead for our inputs, alive as an
endpoint, and the platform needs a crystallinity or morphology descriptor.*
**That is a finding about the platform, not a dead endpoint, and it is worth
more than a dismissal.**

For toxicology there is a third kind. An epidemiological association is a
regression coefficient conditioned on one cohort's confounders — **not a
property of a structure at all**, which is a principled death. But serum
half-life at 11 compounds and renal transporter affinity at 7 are **data
deaths**, and the transporter one carries a named mechanism that explains the
single most important fact about PFAS. **Say which kind of death every time:
principled, data-only, or descriptor-limited.**

### AMENDMENT, after the round-7 method audit: ask "what is this a property of?" BEFORE the dataset search

Round 7 required every endpoint to be derived from the applications literature with a
citation, on the theory that rounds 5 and 6 failed because agents searched for endpoints
nobody in the field uses. **The audit came back and that theory is only half right.**

The dominant failure was not an invented endpoint. It was **the real, standardised,
correctly-cited quantity — which is unmodellable anyway.** Specific migration limit in
mg/kg. Total organic carbon of an extract in mg/L. Kit rating 1-12. Bath surface tension
at 40 dynes/cm under 40 CFR 63.342. All genuinely used, all with units, all with a
standard behind them, and every one an **article-, bath- or assembly-level acceptance
test** that no structure can predict.

**A units-and-citation check catches none of these.** So the citation requirement stays,
and this is added on top of it:

**For every endpoint, before searching for a single dataset, answer: what is this a
property of?** A molecule. An ion pair in a named medium. An interface between two
melts. A cured film on a named substrate. A mixture at a fill pressure. An oligomer
distribution. A specimen. A cell. A population. Write the answer down next to the
endpoint. If the answer is not "a molecule", the dataset search is either pointless or
changes shape, and that has to be known **before** the search, not after it.

**And the inverse failure, which is worse and which nothing currently flags.** Round 1's
error was a FALSE DEATH - search an inferred endpoint, find nothing, call the category
dead. The opposite is a **FALSE LIFE**. HFIP is used as a reaction medium in API
manufacture; reasoning from "fluorinated solvent" gives you logP, boiling point, dipole
moment, vapour pressure - all real, all measured, huge open datasets for each, and **none
of them is why HFIP is used.** The published reason is Kamlet-Taft alpha = 1.96 *combined
with* beta approximately 0, a pair whose entire value is the combination. Search the
inferred endpoints, find abundant data, mark the category data-rich, and ship a model that
cannot tell HFIP from isopropanol. Every number checks out. **When a category looks
data-rich, check that the data is for the reason the PFAS is actually there.**

One honest counterweight so this is not over-applied: for metered-dose inhaler
propellants the inferred endpoints were **exactly right** - vapour pressure and liquid
density at 21 and 54 C, boiling point, GWP, flammability by ASTM E681. One clean match
in five sub-uses audited. The method is not that inference is always wrong; it is that
inference is **unchecked** until the literature and the property-of question are both run.

### AMENDMENT, round 9: SPLIT THE SOURCE GUIDANCE. Dossiers for Q1 and Q3. Primary technical literature for Q2.

Rounds 7 and 8 told every agent that regulatory substitution dossiers are the richest
single source "for Q2 and Q4 together". **For Q2 - the measured endpoint with its units
and its method - that is wrong, and a round-9 agent refuted it from its own sources.**

The Danish EPA construction report contains **no measurement endpoint, no unit and no test
standard** for coatings, wood or stone, and says of itself that its alternatives
assessment "largely reflects industry positions". Its sharpest performance claim is that
the best PFAS-free option lasts "less than 1/4 of the time in accelerated weathering
tests" - **with no standard named**. The OECD coatings report gives **no CAS numbers at
all** and no method for its most-quoted surface-tension series. The ECHA use mappings give
use names only for metal, medical-device and petroleum sectors.

**Every endpoint in that cluster that had a unit, a standard AND a threshold came from:**
a **patent** (AWPA E4-78 anti-swell efficiency), a **trade journal** (prEN 927-5 water
uptake, ASTM D1173 Ross-Miles, maximum-bubble-pressure DST), a **university thesis**
(ASTM F119 grease penetration time), or a **conservation-science paper** (UNI 11432,
EN 15803, EN 15886).

So the guidance is now split:
- **Dossiers, inventories and regulatory assessments → Q1 and Q3.** What substance is
  used where, at what loading, under what trade name, and what is proposed to replace it.
  They are genuinely the best source for this and nothing else comes close.
- **Patents, supplier technical bulletins, trade journals, standards documents and theses
  → Q2 and Q4.** The measured quantity, its units, its method, its threshold, and the
  comparative example where the alternative fails. A patent's "background of the
  invention" plus its comparative examples is the single densest Q2/Q4 source found in
  three rounds.

A dossier that names a property without a method is evidence that **the sector does not
measure it in the open** - record that as "undefined endpoint", or as "undefined at
industry level" where the document is the sector's own essential-use or derogation filing.
It is a finding, not a gap in the search.

### AMENDMENT, round 9: the run-length screen needs a convention, and it does not replace density

The round-8 amendment added longest contiguous perfluoroalkyl run as a third number. A
round-9 agent implemented it in RDKit and found two flaws that must be fixed before the
axis is used to filter anything.

1. **It is head-group sensitive and needs a documented convention.** Defining a
   perfluorinated carbon as an aliphatic C with no H, at least two F neighbours and no
   non-C/F heteroatom neighbour makes **PFOS return a run of 7, not the conventional 8**,
   because the carbon bonded to the sulfonate has a heteroatom neighbour. 6:2 and 8:2
   fluorotelomer acrylates return 6 and 8 because their CF2 chains attach to CH2 rather
   than to the heteroatom. **Fix the alpha-carbon convention before comparing runs across
   head-group classes, and state it wherever a run is reported.**
2. **It is blind to the low-fluorine tail, which is the tail this project exists for.**
   PVF (nF = 1) returns a run of **0** and PCTFE returns **1** - and those are exactly the
   fluorinated members of the project's only structure-keyed cured-film surface-energy
   asset. **Run and fluorine density are COMPLEMENTARY, NOT SUBSTITUTES. Report both, and
   never filter an asset on run alone.**

The amendment still stands on its merits: the Tivida-class motif computes to **nF 15,
F per heavy atom 0.60, run 2** - indistinguishable from PFOS on the first two axes and
separated by a factor of 3.5 on the third. And the formula-expansion trap reproduces
exactly: `F(CF2)8(CH2)2OCOCH=CH2` counts **17 fluorines** where naive tokenisation
returns 3.

### And a dead verdict must come with the chain

A category confirmed dead *with* Q1–Q4 behind it is worth far more than one
without, because the next sweep can check the reasoning instead of repeating
the search.

---

## 0. The rule that changes the most

**Do not evaluate whether the DFT features would help.**

Report what the data is and what has already been built on it. Nothing else.
No DIRECT / INDIRECT / WEAK / NONE column, no mechanistic argument for why a
BDE or a dipole moment ought to predict an endpoint, no ranking of which of the
seven models fits best.

The reason is that an agent cannot answer it. Asked to, an agent will
speculate, and the speculation arrives written in the same voice as the verified
counts, which makes it indistinguishable from a finding. **The feature question
is settled by a benchmark, not by judgment.**

This was my error, not the agents'. Every brief in rounds one and two carried
that column, and several reports came back with confident bindings that later
collapsed — dipole for radiative efficiency, dipole for Hansen δP, "three of
seven models on one endpoint" when only one of the two labels existed in the
open file. All three were argued plausibly and all three were wrong.

What to record instead, where it is a fact rather than a judgment: that an
endpoint's **published incumbent model uses a particular descriptor** — "the
sorption model takes XLogP3 as an input", "the dielectric-strength incumbent
uses adiabatic ionisation energy". That is an observation about someone else's
published work and it is checkable. Where the comparison goes is not the
agent's call.

---

## 1. Provenance, for every data point

A dataset that silently mixes experimental and QSAR-filled values is the single
most common way this work goes wrong, and **it cannot be detected after the
fact.** So record, per data point where the file allows it and per dataset
where it does not:

- **Source** — paper, database, and the **release version**. "OPERA" is not a
  source; "OPERA 2.9 update, `VP_2.9_update.csv`" is.
- **Measured or model-predicted.** Not "provenance unclear" — say which, or say
  that the file does not record it, which is itself the finding.
- **Assay or method.** Stalagmometer or tensiometer. DSC or TGA. Batch Kd or
  isotherm fit. Shake-flask or HPLC.
- **Units**, always, and the temperature or conditions where they matter.

State explicitly whether provenance is recorded **per row** or only at dataset
level. Per-row is what lets a mixed file be used; dataset-level does not.

Instances already caught, as a sense of what to look for: a potency column
populated on all 32,464 rows because it was consensus model output; a column
named `HalfLife.Hours` taking exactly three distinct values, which were bin
medians; a file named `*_imputed.csv` mixing measured and GNN-filled values with
no flag column; `CalculatedLogPapp`, which turned out to mean unit-converted
rather than predicted; a `qm_*` prefix one directory away from three
experimental compilations of the same quantity; 108 rows whose reference field
read `?`.

---

## 2. Application and endpoint agents

**Collect performance endpoints alongside hazard ones.** The property that makes
the chemical work in that application — surface tension, contact angle, thermal
stability, dielectric constant, melt flow. **Hazard-only screening tells you
what to avoid, not what to recommend.**

And for each application, **say which endpoint is the actual decision-maker and
which is nice-to-have.** That ordering sets which models get built first, so it
is not a footnote. If a formulator rejects a candidate on one number before
looking at anything else, name that number.

A caution that has already cost this project time: search at the **molecular**
level, not the performance-rating level. Polymer Td in PolyInfo has 7
fluorinated entries and was declared dead; polymer Tg in the same database has
909. A 130-fold miss, from searching the low-throughput endpoint.

---

## 3. Biodegradation and toxicology agents

Per endpoint, report the four counts that decide feasibility:

1. **Total compounds**
2. **How many contain fluorine**
3. **How many are PFAS-like versus lightly fluorinated**
4. **Label balance**, if it is a classification endpoint

**An endpoint with 4,000 compounds and 11 fluorinated ones is not a PFAS model,
and it is better to know that now.**

Note that (2) is the headline count under the standing counting rule below, and
(3) is supplementary — it describes the asset rather than disqualifying it.

---

## 4. Existing-model agents

For every model found, capture:

- **Split type** — random, scaffold, or temporal
- **The metric and its value**
- **Test set size**
- **Whether code or weights are public**

**A performance number without the split is unusable for comparison.** An R² of
0.99 on a random split over an interpolation grid and an R² of 0.65 on a
cluster split are not the same claim and cannot be put in the same table.

**Flag anything reproducible — those are the six papers.** A model with public
code or weights, a stated split and a reported test size is a model that can be
re-run and beaten. That is the whole point of finding it.

---

## 5. Replacement-route agents

For each proposed replacement, note whether it is **commercial, patented, or
hypothetical**, and **what it replaces in what application.**

**A route to a molecule nobody can make is not a screening candidate.**

---

## 6. Structure hygiene — everyone

**Flag datasets that lack machine-readable structures.** A trade-name-keyed
table is not a dataset for this purpose, however large. Already met: the NASA
outgassing database, CARB and SCAQMD fume-suppressant product lists, chemical
compatibility charts.

**Flag salts, mixtures and polymers rather than dropping them.** Mundane, and it
is the gate that actually stops the work. Already met: a dye measured in
tetrabutylammonium hexafluorophosphate, where the fluorine belongs to the
supporting electrolyte and not to the molecule; copolymers written as two
comma-joined SMILES in a single homopolymer cell, 579 rows of them, every one
silently failing to parse; a permeability deposit with every chlorine stripped,
so PVC was written `*CC()*`.

---

## 7. The counting rule, unchanged

**"Has fluorine" (nF>0) is the headline count.** The models are for any
fluorinated molecule, and a PFAS replacement may carry a single fluorine atom.
Both ends of the fluorination range matter.

A PFAS-substructure or chain-length breakdown is supplementary information. It
is never the headline and never grounds for demoting a dataset. Do not discount
a set for being short-chain, or for containing fluorinated pharmaceuticals and
agrochemicals.

**Do not reject an endpoint for having only 30–80 fluorinated compounds.** The
features are appended during fine-tuning, so a large mostly-non-fluorinated
base plus a modest fluorinated subset is usable.

### AMENDMENT, round 8: nF AND FLUORINE DENSITY CANNOT SEE THE REPLACEMENTS. ADD RUN LENGTH.

Every dataset audit in this project has reported **nF>0, fluorine density, and the nF <= 3
tail**, treating the low-fluorine tail as the proxy for replacement chemistry. **That axis
is blind to the actual post-PFOA replacements, and the blindness was found in a supplier's
own brochure.**

Merck's Tivida FL grades are described by Merck as **branched, ultrashort C2 and C3
fluorinated alkyl groups**, and an SC Johnson patent writes one as **(C2F5)3**. Total
fluorine is around fifteen. On our axis that is a mid-fluorine compound, nowhere near
nF <= 3 - and it **is** the replacement class that displaced PFOS in inks, cleaners and
coatings.

**The quantity that separates a replacement from an incumbent is the LONGEST CONTIGUOUS
PERFLUOROALKYL RUN - the number of consecutive fully-fluorinated carbons - not the total
fluorine count and not F per heavy atom.** PFOS is a run of 8. Tivida is a run of 2.
Both can carry similar total fluorine.

So from now on, report **three** numbers per asset, not two:
1. **nF>0** - unchanged, still the headline, still the count that says whether the asset
   has any fluorine in it at all.
2. **Fluorine density** - nF per molecule or F per heavy atom, unchanged, still the test
   for decorative fluorine (a BF2 dye core is 2 F on 27 heavy atoms; a refractive-index
   benchmark was 88% fluorinated by presence and decorative by density).
3. **Longest contiguous perfluoroalkyl run, by RDKit substructure, and its distribution.**
   This is the new one and it is what decides whether a dataset contains the chemistry
   the project exists to screen.

**Why this matters more than it sounds.** A file can be written up as "zero at nF <= 3"
and either contain the entire replacement chemistry or lack it completely, with no way to
tell from anything we recorded. Every dataset entry already in the map carries that blind
spot, so every one of them is a re-audit candidate on this axis alone.

Chain counting, where reported at all, must be RDKit substructure matching.
Regex silently undercounts branched SMILES, because nested branch notation
breaks `(F)(F)` adjacency — one agent's own first pass found 1 long-chain
compound where RDKit found 23.

---

## 8. Confidence tiering, unchanged

- **VERIFIED** — you opened the file and counted
- **REPORTED** — from a paper or landing page; a hypothesis, not a count
- **UNCERTAIN** — neither

If a host is blocked, say so plainly and give the **exact direct file URL** so
it can be fetched from a machine that reaches it. Never infer a file's contents
from its abstract or its title.

Record counts, compound counts and independent reference counts are three
different numbers. Worked example: a paper reporting 390 interfacial-tension
data points had 5 distinct surfactants, crossed with 9 alkanes, temperature and
concentration, zero of them fluorinated, and reported R² 0.9939.

---

## 9. Route tagging, unchanged

Tag each endpoint **PFAS-ROUTE**, **PFAS-FREE-ROUTE** or **BOTH**, and **name
the incumbent's criterion and the alternative's criterion wherever they
differ.** That asymmetry is where a screening platform misleads.

A test whose output is a grade, class, rating or pass/fail is route-biased by
default; a test whose output is a physical quantity with units usually is not —
**but not always.** MIL-PRF-24385 requires a spreading coefficient above 3
against cyclohexane, which has units and is still route-biased, because
fluorine-free foams measure negative and do not form a film at all. The real
test is whether the quantity encodes the **incumbent's mechanism.**

---

## 10. Push back

If you think an endpoint everyone assumes matters actually does not, say so and
argue it. The most valuable single contribution from round one was an agent
arguing that its branch's headline endpoint was unmodelable in principle.

---

## ROUND 9 CLOSE — the method result, and the most important lines in this file

An agent was asked to score, after the fact, how many of its eight categories'
real published functions were reachable **by inference from the category name
alone.** Result: 2 of 8 fully, 2 partially, 4 wrong. The pattern is sharper
than the count.

> **Inference reliably recovers the FUNCTION and reliably fails on the
> DISCRIMINATOR.**

And in **both** categories where inference was fully correct, it was correct
about a **screening gate** — the worst possible place to be right, because a
gate endpoint passes every downstream quality check (clean units, a real
standardised method, abundant fluorinated data, per-row provenance) and ranks
nothing.

Of the four wrong: three named a plausible molecular quantity in place of a
system-level one (elastomer swell for a crosslinked network; electron affinity
for an in-cell detector response; oxidation induction time for a bomb pressure
drop). One named a quantity that **does not exist** in published form
(analyte–polymer Kd).

**The step that caught all six failures was the what-is-this-a-property-of
step, not the dataset search.** Every verdict was decidable before any dataset
was looked for. In the agent's own words: *the dataset search changed no
verdict in this cluster — it only sized the damage.*

That is the justification for the round-7 reordering. Keep the order: Q1–Q4,
then what-is-this-a-property-of, **then** the dataset search. Never the
other way.

### Rule 9 / Rule 2 conflict — ruling

Three agents hit this independently, so it needs settling. A longest-contiguous-
run **distribution** cannot be computed for any external dataset from a landing
page, README or metadata call: it needs the structure column, and Rule 9 forbids
pulling the bytes.

**Resolve in Rule 9's favour.** Compute the three fluorine numbers on the
cluster's **named substances** instead, and record the exact one-line query that
would settle each asset. Write "not computable under Rule 9" in the cell — never
leave it blank, and never let the conflict be resolved silently by omission.

### Run length — all four caveats, consolidated

The round-8 amendment added longest contiguous perfluoroalkyl run as a third
fluorine number. Round 9 put it through four independent implementations:

1. **Head-group sensitive.** PFOS reads 7 or 8 depending on the α-carbon
   convention. Fix the convention and state it.
2. **Blind to the low-fluorine tail.** PVF reads 0, PCTFE reads 1 — exactly the
   fluorinated members of our only structure-keyed cured-film surface-energy
   asset. Run and density are **complementary, never substitutes.** Never
   filter on run alone.
3. **Degenerate for polymers.** PTFE's repeat unit reads 2 against a physical
   run of ~10⁴; PVDF's reads 1 against 0. Either compute on an n-mer expansion
   with a stated n, or declare it undefined for polymers. **Do not print 2 for
   PTFE.** For copolymers it is worse: FKM monomers read 0–1 and the polymer's
   run depends on the VDF/HFP/TFE sequence distribution, so the discriminator
   is itself a **distribution property** and two lots of one grade can differ.
4. **Blind to inorganic fluorides.** SF₆ reads run 0 at the highest fluorine
   density in its cluster, because it has no carbon — and in tracers and in
   electrical insulation the incumbent is exactly that class. The axis needs a
   documented exclusion, not a silent zero.

**And the one confirming case, which is why the axis stays.** For PFPE
lubricants the run reproduces the published oxidative-stability ordering —
Fomblin Z-type –(CF₂O)ₙ– run 1 < Krytox K-type run 3 < PTFE decamer run 10 —
**for the stated mechanism**: ether oxygen interrupts the perfluoroalkyl run,
–OCF₂O– lowers stability, PTFE has no ether oxygen and sets the 570 °C ceiling.
Fluorine density does not reproduce it (0.588 / 0.632 / 0.688, monotone, silent
about where the oxygens sit).

**Net: the run axis works where heteroatoms interrupt a backbone, and fails for
polymers, for low-fluorine tails and for inorganic fluorides.**
