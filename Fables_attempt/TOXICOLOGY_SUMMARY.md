# Toxicology — category summary, corrections, and route split

Written 2026-11-25. Full agent report: `agents/AGENT_toxicology.md`.

---

## A correction I owe, first

Earlier today I told Nate that CERAPP and CoMPARA contain **no experimental label
column at all** — that all 80,000 records were model consensus output. That was
wrong, and the error was mine rather than the data's.

I scanned both files and printed only the first twenty-odd field names. Both
files list their consensus and concordance fields early and their experimental
fields later, so the truncated view showed only predictions and I concluded
there were none of the other kind. There are:

- **CERAPP**: `Observed_class_binding` on 7,283 compounds, of which **445 are
  fluorinated**; agonist 6,319 (392 fluorinated); antagonist 6,539 (378).
- **CoMPARA**: `BD_class_Exp` on 31,778 rows, 2,124 fluorinated — though see the
  discrepancy below.

The verdict on both is still DEAD, but for honest reasons rather than the one I
gave: the labels are binary calls plus a five-level *word* bin ("Active (very
weak / weak / medium / strong)") rather than a continuous AC50; the incumbent is
a regulator-endorsed consensus of 48 and 91 models from 25 and 35 groups; and
receptor binding is pocket-shape and hydrogen-bond complementarity, which none
of the seven DFT models addresses.

The lesson is the same one the Degitz curves taught in Round 18: **look at the
whole of the data before writing the conclusion.** A truncated listing is not a
schema.

### The trap that *is* real in those files

CERAPP's `Potency_binding`, `Potency_agonist` and `Potency_antagonist` columns
are populated for **all 32,464 rows**, because they are consensus predictions.
Only the `Observed_*` columns are measurements. A naive read yields a
32,464-row "potency dataset" that is 78 per cent predictions.

CoMPARA carries a discrepancy neither we nor the agent could resolve from the
file alone: `BD_class_Exp` has 31,778 Active/Inactive labels, but
`BD_class_Exp_binary` has only 3,524 (195 fluorinated) and `BD_potency_Exp` only
3,538. A ninefold gap between two columns that both claim to be experimental
binding class, with no field in the file explaining it. Anyone quoting "2,124
fluorinated AR measurements" is probably quoting about 195.

---

## One finding that must be quarantined, not used

The agent reports a measured gain from the BDE features on acute oral LD50:
cluster-split MAE 0.600 structure-only falling to **0.560 with per-bond BDE as
graph edge features** (R² 0.613 to 0.655), with the six *scalar* DFT properties
giving nothing under the same split.

That number comes from `Toxicology_Model/DNN/` — the folder Nate explicitly
ruled out of scope: *"Dont look at other Claude's work. WE keep going in regular
circles there."* The agent was not told about that boundary, so this is my
omission in the brief, not its mistake.

**Treat the 0.600 → 0.560 figure as a lead, not as evidence.** It is the only
place in the whole project where a DFT gain has reportedly been measured rather
than argued, which makes it valuable enough to reproduce from scratch — our own
split, our own three arms, our own cluster bootstrap — and not valuable enough
to build a plan on until we have. If it survives independent reproduction it is
the single most important result in the project. If it does not, we have avoided
the circle.

Note also what it claims: the gain came from BDE as **edge features across the
whole molecule, C–H sites included**, not from scalar aggregates. That is a
different use of the model than "append seven numbers," and it is a use the
MDE framework does not yet cover.

---

## The BDE scope question, now settled

The agent flagged three rows as contingent on whether the BDE model handles
C–H bonds on an absolute cross-molecule scale. Measured from the training data
today, it does:

| | |
|---|---|
| Bond types in `BDE_Table.csv` | **14** — C–F 4,615 · C–C 3,936 · C–O 1,275 · **C–H 748** · H–O 437 · C–S 416 · O–P 178 · O–S 145 · C–N 115 · N–S 103 · C–P 68 · C–Cl 58 · H–N 42 · F–S 6 |
| C–H parents | **242 distinct**, BDE 86.0–115.9 kcal/mol |
| Label scale | **absolute kcal/mol**, 48.6–188.4 across 615–642 parents |
| Solvents | Water, DMSO, Gas |
| Charge states | Protonated 7,885 · Deprotonated 4,368 |
| Holdout | **`Parent_SMILES`-level, 15 %** — whole molecules held out |
| Holdout MAE / R² | **1.065 kcal/mol** · 0.984 |

So all three contingent rows resolve in favour: **5.3 hepatic clearance** gains a
DFT story, **1.1 LD50**'s edge-feature gain should reproduce, and **4.5 CYP**
keeps the agent's own sharper distinction — the BDE argument belongs to
metabolic stability (H-abstraction), not to inhibition (heme coordination).

### The constraint that replaces it

Scope was never the real limit. Precision is. Propagating the model's error
through Evans–Polanyi, Ea = α·BDE + β with α ≈ 0.3–0.5 for OH H-abstraction:

| BDE uncertainty | induced error in log k(OH) |
|---|---|
| 1.065 kcal/mol (holdout MAE) | **0.23 – 0.39 log units** |
| 2.45 kcal/mol (90 % conformal band) | **0.54 – 0.90 log units** |

The feature arrives carrying about a third of a log unit of its own noise
typically, and close to a full log unit in the tail. It can only help where the
baseline error is meaningfully larger than that. **The question to measure next
is the incumbent error and noise floor for fluorinated k(OH)**, from
AtmVOCkin's 289 entries.

Two secondary cautions. Atmospheric k(OH) needs **gas-phase** C–H bonds, and
only **169** of the 710 C–H rows in the training/validation set are gas phase
(308 water, 233 DMSO) — that is the applicability-domain number to watch against
the model's own 0.705 Tanimoto domain threshold. And `ML_Models/` holds a
superseded June model at **1.668 MAE** beside October's 1.065; `predict.py`
defaults to that folder, so any caller without an explicit path gets the worse
model.

---

## The nine categories swept

### Worth pursuing

**Transthyretin (hTTR) competitive displacement** — the strongest entry in
toxicology, and it got stronger when the real incumbent was found. Not Weiss's
multilinear model on 24 compounds as our chart said, but Evangelista, Chirico &
Papa, *Toxics* 2025, **13**, 590: an LDA classifier on four PaDEL descriptors
and an MLR regression at R² 0.81 on three. Those seven descriptors — GATS3e,
ATSC6p, GATS8m, MIC2, piPC5, GGI9, AATSC0e — are **connectivity and
atom-weighted autocorrelation indices with no electronic content whatsoever.**
T4 displacement from the TTR channel is a halogen-rich electrostatic recognition
event, and the published model has no electrostatic term at all. Against a
68-compound regression set with a measured **0.041 log-unit** noise floor, CC BY
3.0, single assay, single campaign. Counts correct to **123 for classification
and 68 for regression**, not 75.

**Caco-2 apparent permeability** — **1,297 fluorinated compounds** of 4,583
unique, 520 of them matching the OECD PFAS definition. The largest fluorinated
toxicokinetic count in the project, and our chart recorded it as "present,
uncounted" while the file sat on disk. One condition before anything else:
establish what `CalculatedLogPapp` means. If it is QSPR-estimated the row
collapses.

**Rat acute oral LD50** — 772 fluorinated with experimental values, of which
**442 match the OECD PFAS definition** and 330 are fluorinated non-PFAS; floor
0.243; EPA's own train/test split. Plus a free upgrade: of those 772, **522 are
numeric and 250 are censored or range-only** (`>5001`, `2001-5000`), and a
GHS-category auxiliary head recovers the 250 the regression must discard. Across
the whole file, 11,983 rows carry a label string but only 7,948 a number —
**4,035 entries are intervals wearing a number's clothes.**

### Count corrections to the spine

| Endpoint | We had | Actually |
|---|---|---|
| Plasma fraction unbound (fup) | 171 / 1,613 | **596** fluorinated / 3,229 |
| Intrinsic hepatic clearance | 66 / 551 | **189** fluorinated / 1,346 |
| Caco-2 permeability | "present, uncounted" | **1,297** fluorinated |

All three because we counted the `.sdf` files (OPERA 2.x) when the `.csv` files
in the same archive are the 2022 updates. Both were on disk the whole time.

### Partly overturned

**PPARα activation** was marked DEAD on a 16-compound EC50 set. The regression
verdict stands. The **classification** verdict does not: ToxCast's
`ATG_PPARa_TRANS_up` has **204 fluorinated compounds** with hit-calls, 109 of
them PFAS-matching, 24 positive. Twenty-four positives is still thin, but
**PPARγ (94 positives of 204) and PXR (95 of 204) are far better balanced** and
were never examined. Pursue only as auxiliary heads, with no DFT claim attached.

### Genuinely new

**Zebrafish developmental screen** (`Tanguay_ZF_*`) — 18 endpoints, **135
fluorinated compounds**, 2,414 labels, 274 hits. The best-covered fluorinated
developmental resource found anywhere, and it was not in our catalogue. Single
lab, single protocol, hit-calls — so K ≈ 1 for a cluster bootstrap. Worth an
afternoon of scoping, not a project.

**DSSTox PFAS master list** — 9,896 structures with QSAR-ready SMILES, ToxPrints
and OPERA 2.7 predictions already attached, public domain, already on disk. Not
an endpoint; a ready-made application domain for the whole platform.

### Dead, with reasons that no extra data fixes

**Serum elimination half-life — 11 compounds, 91 records, 19 references.** The
defining PFAS property, the thing everyone means by "forever chemicals," and its
own EPA authors could build only a **four-bin classifier** from it, nine of
whose sixteen predictors are physiological or categorical rather than chemical.
This carries a warning for how the platform is described: it cannot predict
persistence *in the body*, and neither can anything else.

**Renal and hepatic transporter interaction — 7 PFAS, 2 transporters.** This is
the mechanism that *explains* the half-life, and ToxCast has zero OAT, OATP or
NTCP endpoints among its 617. Like the deiodinases it must be generated rather
than found; unlike the deiodinases, none of the seven models would help even if
it existed, so it is not a target to generate data for.

**NOAEL / LOAEL — dead on principle.** A NOAEL is the highest dose the
experimenter happened to test that showed nothing, then adjusted by a risk
assessor's judgement. We proved the same defect for aquatic NOEC with a measured
floor of 0.798 log units. Mammalian NOAEL is that defect plus a
regulatory-assignment layer.

**Epidemiological endpoints — dead on principle, and the principle generalises.**
An epidemiological association is a regression coefficient conditioned on one
cohort's confounding structure. It is a property of a population, not of a
structure, and no quantity of cohort data makes it a QSAR target. This
strengthens our existing immunotoxicity conclusion rather than repeating it.

Also dead: hERG (20 fluorinated in reach, very strong incumbent), micronucleus
and comet (no open fluorinated compilation), HT-H295R steroidogenesis at the
verifiable count of 55 compounds, thyroid peroxidase inhibition, L-FABP binding
(17 rows, several non-detects), volume of distribution and placental and milk
transfer.

---

## The route split — and the asymmetry worth naming

Most toxicology endpoints apply to both routes. Three do not, and they all run
the same direction:

**Skin sensitisation, Ames mutagenicity, and micronucleus are almost purely
PFAS-FREE-ROUTE endpoints.** Perfluoroalkyl acids are weak sensitisers and
consistently Ames-negative; there is no structure–activity signal to find on the
PFAS side. The replacements are where the risk actually sits — acrylates,
epoxides, isothiazolinones in fluorine-free foams, silane coupling agents,
aromatic amines in some coating chemistries. These are classic sensitisers and
classic mutagens.

**This is the clearest case in the whole project of an alternative being judged
by a criterion the incumbent passes trivially.** A screening platform that
scores both routes on the same endpoint list will systematically flatter PFAS
and penalise their replacements, not because the replacements are worse but
because the endpoint was never a discriminating test for the incumbent. Any
comparison the platform outputs has to carry that asymmetry on its face.

Two more route-asymmetric rows. **Inhalation LC50** is where the volatile
fluorinated alternatives (HFOs, fluoroketones) are judged, while F3 foams and
siloxanes are mostly non-volatile — so it is a fluorinated-route problem
specifically, and there is no open data for it. And **relative potency factors**
are asymmetric in the most literal way available: an alternative with no
assigned RPF is treated as having none, not as having an unknown one.

---

## Where the orphaned oxidation-potential model might live

Of the seven models, oxidation potential has the thinnest home in the project —
a 45-compound perfluoroalkyl-halide set with no SMILES. The agent found a better
candidate, and could not verify it: **skin sensitisation is Michael addition and
SNAr electrophilicity against cysteine and lysine**, which is a real mechanistic
handle that an oxidation potential and a HOMO–LUMO gap feature address directly.
The published incumbents are structural-alert and reactivity-alert systems —
rule-based, with no computed electronic term.

If an open LLNA or OECD 497 defined-approach set holds **150 or more fluorinated
or fluorine-adjacent compounds**, that row moves straight to PURSUE and the
oxidation-potential model has its first real destination. The OECD annexes and
the NICEATM databases were unreachable from the agent's session. They are
reachable from Nate's machine, which is how every other blocked item in this
project has been closed.

---

## The traps found, recorded so they are not re-walked

1. **ToxCast's 117,363 fluorinated labels are every one a binary hit-call**, at
   an assay-specific, concentration-range-dependent threshold, pooled silently
   across ten-plus vendors with different cytotoxicity-burst handling. The raw
   count is seductive and the label is categorical.
2. **The public half-life prediction file** has a column named
   `HalfLife.Hours` that takes exactly **three distinct values** — 53, 790 and
   29,000. They are bin medians. A four-category classifier output wearing a
   number's clothes, and all 6,446 rows are the same species, sex and route.
3. **CERAPP's potency columns** are predictions on all 32,464 rows.
4. **Thyroid peroxidase inhibition shows an 82 per cent hit rate** because the
   assay was run on a pre-enriched set of suspected thyroid actives. The base
   rate is meaningless and a classifier would learn nothing. A textbook
   selection-bias trap.
5. **Mitochondrial and cytotoxicity endpoints exist mainly to *define* the
   burst that invalidates other hits.** Using them as a target inverts their
   purpose — but using them as a covariate is the right way to clean the
   nuclear-receptor rows. A genuinely useful repurposing.
6. **The LD50 species question has no answer because there is no species
   field.** `ldtoxdb-raw.csv` is 13,329 unique compounds from three sources —
   CATMOS 10,646, "IT" 1,580, TEST 1,103 — with a `Source` column and no
   `Species` column. All three are nominally rat acute oral; species is implied
   by source and never recorded. The **103 mouse-only molecules in Nate's notes
   are not in LDToxDB at all** and entered through a separate merge. That merge
   is the thing to audit. Structure classes there: 467 OECD-PFAS-matching, 375
   fluorinated non-PFAS, **842 fluorinated** against his working note of 977 —
   so his fluorine filter is looser than the OECD-matching one, and the two
   should be reconciled.

---

## Still unverified, and reachable from Nate's machine

1. **invitrodb v4.2** (EPA figshare record 6062623, version 14, 2025-09-03).
   Every ToxCast and Tox21 count above is a circa-2015 lower bound. The one
   query that matters: **how many fluorinated compounds are in HT-H295R in
   v4.2?** The verified figure of 55 kills the row; Houck's 142-PFAS library
   post-dates the snapshot and may lift it past 200, which revives it.
2. **LLNA / OECD 497** — see above. The highest-value unresolved question in
   toxicology.
3. **ChEMBL v37** — hERG, CYP inhibition and cytotoxicity fluorinated subsets
   unmeasured. Expected value low given incumbent strength, but unmeasured.
4. **Hansen Ames benchmark** — fluorinated subset unmeasured.
