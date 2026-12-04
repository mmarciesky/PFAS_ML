# Provenance audit — the rulings that change the modelling

Returned 2026-11-25. Every count below was produced by opening the file.

---

## 1. CATMoS injects 250 fabricated point values, and the column we were using hides it

**`CATMoS_LD50_mgkg` silently converts censored measurements into point
estimates.** All 772 fluorinated experimental values in that column are numeric
— there are no censored strings in it at all. The censoring lives in a different
column, `CATMoS_LD50_str`, where **250 of the 772 carry an interval or an
inequality**: `>5001` on 69 rows, `2001-5000` on 51, `501-2000` on 45, `>2001`
on 37, and nine further forms.

For those 250 rows `CATMoS_LD50_mgkg` holds a **bin surrogate**:

| censored string | surrogate written into the numeric column | rows |
|---|---|---|
| `>5001` | **7500.0** | 49 |
| `2001-5000` | **3500.0** | 30 |
| `>2001` | **2751.0** | 29 |
| `501-2000` | **1000.0** | 37 |

**Only 61 distinct surrogate values cover all 250 rows.** This is the same
pattern as the half-life file whose `HalfLife.Hours` column took three distinct
values, and **from `CATMoS_LD50_mgkg` alone it is undetectable.**

**The filter.** `CATMoS_logLD50_data` is blank on exactly those 250 rows and
agrees with log₁₀ of the mg/kg value to within 0.026 on the other 522 — but it
**leaks 10 rows** (eight at `>10000` and two ranges do carry a value). So the
clean condition is both at once: **`CATMoS_logLD50_data` present AND
`CATMoS_LD50_str` fully numeric → 512 of 772 fluorinated records.**

Whole-file arithmetic: 11,989 rows with a value, 7,948 uncensored, so **4,041
censored entries wearing a number's clothes.**

**Correct the record: 512 usable fluorinated LD50 labels, not 772.** Using the
column unfiltered puts 250 invented numbers into a 772-row set.

### And a measurable noise floor, from the duplicate structures

The 772 records are 749 unique InChIKeys — 20 duplicated structure groups. Those
groups give an observable floor: **median |Δlog₁₀| 0.151, mean 0.251, max 1.49,
implied RMSE floor ≈ 0.305 log₁₀ units.** Two groups are pathological: a 31.2×
disagreement (4.68 against 0.15 mg/kg) and a 7.0× one (1120, 1120, 160).

**No model on this data can honestly be reported below about 0.3 log₁₀ RMSE.**
Also worth noting: `N_LD50` shows **74 of the 772 are multi-study aggregates**,
so the per-row value is already a consensus in those cases.

---

## 2. SurfPro's measured fluorinated CMC count is 19, not 50

The statement "`Ref_CMC` is 0 of 1,359, so every CMC traces to a source" is
**literally true and substantively false. A source can be a modelling paper.**

Filtering each property's own reference column for missing, `calculated`, or one
of the five modelling DOIs:

| property | values | no ref | `calculated` | modelling DOI | **measured** |
|---|---|---|---|---|---|
| **fluorinated subset** | | | | | |
| CMC | 50 | 0 | 0 | **31** | **19** |
| surface tension at CMC | 18 | 5 | 0 | 1 | 12 |
| Γmax | 18 | 1 | 0 | 0 | 17 |
| A_min | 18 | 5 | 0 | 0 | 13 |
| πCMC | 6 | 1 | 0 | 0 | 5 |
| pC20 | 6 | 4 | 1 | 0 | 1 |
| **whole file** | | | | | |
| CMC | 1,359 | 0 | 0 | **417** | **942** |
| surface tension at CMC | 932 | 45 | 7 | **651** | **229** |
| Γmax | 700 | 61 | 0 | 0 | 639 |
| πCMC | 707 | 208 | 111 | 0 | 388 |
| pC20 | 636 | 114 | 210 | 0 | 312 |

**31 of 50 fluorinated CMC values — 62 per cent — cite a modelling paper**, 19 of
them one paper alone. Whole-file, 31 per cent of CMC and **70 per cent of
air–water surface tension** do the same.

So the surfactant counts collapse twice over: the headline 51 fluorinated is a
CMC count, the surface-tension column holds 18, and **the measured fluorinated
CMC count is 19.**

Everything else about SurfPro checks out exactly — the 569 `calculated` tokens
across six columns, the nF distribution with its minimum of 4, the 32
modelling-DOI property values. And two clearances: **1,503 versus 1,624 is a
version difference stated in the repo's own README** (V2 merged duplicate
structures after verifying SMILES), and **`surfpro_imputed.csv` has an exact
undocumented detector — `<property>_std == 0.0` marks the measured rows**,
confirmed 1,345 of 1,345 and 913 of 913 and so on down, with one leak per column.

One structure-hygiene point that matters: **1,158 of 1,503 SurfPro SMILES are
multi-component** — ionic surfactants written `cation.anion`. That is correct
chemistry, so a blanket "drop mixtures" step would destroy three-quarters of the
file.

---

## 3. The BP side cannot be curated, because there is nothing upstream to curate toward

**`BP_QR.sdf` has no reference field at all.** Its fields are the value, the
train/test flag, a `qc_level` blank on 664 rows, structures and identifiers.
Nothing else.

So the VP/BP asymmetry is not a curation backlog. **VP has 371 real literature
citations and BP has zero**, and no amount of work on our side creates them.
Correct the plan accordingly: the 2.9 update CSV is the only BP file with any
per-row source, and that source is aggregator-tier.

Two corrections to the VP side as well. **371 citations, not 394** — 394 counted
reference-field *values*, and 97 rows carry two or more pipe-joined. And the
**108 `?` rows are cleared**: they are **set-identical to the 108 rows with a
blank train/test flag**, verified both directions. OPERA excluded every unsourced
row from both train and test, so nothing was laundered into the model. It
remains a defect only for anyone re-splitting the file themselves, which is now
a one-line filter.

---

## 4. Your BP workbook is better than I recorded, and it holds the highest-value hour of work available

`BP_2.9_update_checked_targeted.xlsx` is **not** a 25-row stub. The 25-row sheet
is the Summary; the workbook also carries **`Checked_BP` at the full 2,426 × 30**,
plus `External_Checked`, `Review_Flags` and `Status_Counts`.

**And it has a column the VP workbook does not: `source_type`** — which tags
*what kind of number the external source reported*. It is the most valuable
column in either file, and it immediately exposes the thing it was built to
catch: of 24 externally-checked rows, **nine are tagged `predicted`** and seven
carry a status of `confirmed_consistent_with_external_predicted_range`.

**Seven rows were "confirmed" against a model prediction on a vendor page.**
They are caught — but caught *only* because `source_type` exists.

**So the single highest-value edit available is backporting `source_type` into
the VP workbook**, whose 34 checked rows currently have no way to distinguish a
measured vendor value from a predicted one. About an hour's work.

Three more, in order:
- **Fix the vocabularies before adding rows.** `source_type` has synonym drift
  (`predicted` 9 / `external_predicted` 1; `rough_estimate` 3 /
  `external_estimate` 2; `property_pages` / `property_page` /
  `external_property_page` one each) and `curation_status` has **17 values for
  24 checked rows** — a vocabulary larger than its data. Collapsing both now is
  a find-and-replace; after another 2,000 rows it is a migration.
- **Re-aim the targeting at fluorine.** 2 of 338 fluorinated BP rows and 34 of
  3,945 VP rows are checked, and the VP fluorinated subset appears to have had
  no targeted attention at all. **The 338 BP plus 352 VP fluorinated rows are
  690 rows — a tractable complete pass, and the only pass that serves the
  platform.**
- Resolve the 10 null `corrected_BP_C` values.

The VP workbook's own pass: schema is per row, **content is 34 rows, 0.86 per
cent.** 3,911 rows read `not_checked_retained_original`, only 17 differ from the
original value, and `corrected_source` is `ChemicalBook` only — so the
correction tier is still a web aggregator. The README is good and states the
temperature caveat explicitly.

---

## 5. Caco-2: the count question is settled, and the extra rows are a counterion trap

**Use `Canonical_QSARr` → 1,300 fluorinated.** All 22 extra rows that appear
under `Original_SMILES` are **trifluoroacetate salts** — `Salt_Solvent` is
`OC(C(F)(F)F)=O` on every one of the 22, and **the fluorine is entirely on the
TFA counterion.** That is the supporting-electrolyte trap, found live in a file
we were about to count.

`CalculatedLogPapp` stays cleared, now quantified: the twelve commonest values
are log₁₀ of round-number Papp — −7.000000 on 84 rows, −6.698970 on 63,
−6.301030 on 57 — covering 613 of 4,601 rows between them. Unit conversion, not
prediction. The 9 rows at exactly −8.000000 are all CHEMBL-sourced with the
lowest permeability classes, consistent with a detection limit recorded as an
equality: drop them.

---

## 6. The `chemicals` package has two silent laundering vectors in its default lookups

**`dipole_moment(CAS)` with no `method=` falls through to computed data.** It
walks CCCBDB → Muller → Poling → **PSI4_2022A**, where `psi4_dipoles.tsv` is 411
rows of Psi4 1.3.2 quantum-chemistry output. The three experimental compilations
union to 692 CAS. **310 of the 411 PSI4 CAS — 75 per cent — appear in no
experimental table**, so for those the default call returns a computed dipole
with no signal that it is computed. **31 per cent of the 1,002 CAS reachable
through `dipole_moment()` are computed-only.**

This matters directly: the Poling table's 50 experimental fluorinated dipoles
are a real external set for the dipole model, **but only if the call names its
method.** The docstring is honest and `dipole_moment_methods(CAS)` discloses the
source — on request.

**`hansen_delta_p(CAS)` does the same across four tables**, walking Ruben →
Alshehri → hspipy → Schrier and returning the first hit with no indication of
which table, which route, or which of the 130 conflicting values you received.

And a general note on the package: of 133 tables, **exactly two carry a
reference-like column.** It also holds `joback_predictions.tsv`,
`fedors_Vc_predictions.tsv`, `wilson_jasperson_Tc_Pc_predictions.tsv` and
`Travis_Kessler_Combustdb_predictions.tsv` — all model output, all distinguished
from the experimental tables only by filename.

---

## 7. The δP ruling, which corrects the previous ruling in three places

**The route tag covers 15 rows of 1,192 — 1.3 per cent — not 118.** The earlier
figure conflated genuine route tags with isomer and synonym markers. The
reproducible number near 118 is **120 rows containing any parenthetical at all**,
across 101 distinct parentheticals, of which the overwhelming majority are
`(Cis)`, `(Trans)`, `(Mix)`, `(Freon113)`, `(TNT)` and the like. **Eightfold
overstatement of how much of that file is provenanced.**

**Duplicate disagreement is worse than recorded, not better: median 5.4, max
8.3** (median 5.0 grouping by SMILES). The recorded 2.9 is not reproducible
under either grouping. Ten CAS groups disagree, and **eight of the ten are
tagged** — so the file is not silently mixing routes, it is openly mixing them
in the wrong column.

**The symmetry evidence is overstated and three of its four cases are
self-flagged.** Carbon tetrachloride and carbon disulfide each carry **both** a
0.0 row tagged `(0 Dipole Moment)` and a non-zero row tagged
`(P By Group Cont.)`; carbon dioxide's 6.3 is tagged `(Fit = 1.0)`, i.e. flagged
as a sphere-fit artefact. **Only 1,4-dioxane at 1.8 is untagged and
unexplained.** And the compilation gets the easy cases right — benzene,
cyclohexane, methylcyclohexane, **hexafluorobenzene** and three others all at
exactly 0.0.

**The bigger problem is cross-compilation disagreement**, which nobody had
looked at. Across the four `chemicals` Hansen tables, **130 CAS appear in more
than one with disagreeing δP: median spread 1.40, p90 5.00, maximum 46.8** against
a real range of about 0–20. The worst are not route disputes but outright
errors: 1,1-dichloroethylene reads **δP 52.0 in hspipy against 5.2 in two other
tables**, and oleic acid **28.0 against 2.8**. The hspipy file has three values
above 25 and two of the three are wrong by a factor of ten. Anyone merging the
four inherits those.

**And for the fluorinated subset specifically, δP carries a structural prior
rather than a measurement.** All seven perfluoroalkanes and perfluorocycloalkanes
in the file — perfluoroheptane, perfluorohexane, perfluorobutane,
perfluoropentane, perfluoromethylcyclohexane, perfluoro(dimethylcyclohexane),
hexafluorobenzene — plus hexafluoro-1,3-butadiene and three HFCs carry **δP
exactly 0.0.** That is symmetry reasoning written into a data column. **Fitting
or validating a δP model on those rows measures the prior, not the chemistry.**

**New defect: 25 of the 1,192 CAS are malformed, and 12 have been mangled by
spreadsheet date autoconversion** — 1,3-dichloro-2-fluorobenzene carries
`5/5/2268`, phosphorus trichloride `12/2/7719`, sulfur dioxide `9/5/7446`. Three
of the blanks are fluorinated entries, and one row holds two CAS numbers. **Any
CAS-keyed join silently drops or mis-joins those rows.**

Ruling: **no δP in this project may be used as a measurement without naming its
compilation and its row.** `HSP_SMILES.csv` is the only usable one, and only
after dropping the ten disagreeing groups and repairing the 25 CAS. Never call
`hansen_delta_p` without `method=`.

---

## 8. polyVERSE is not CC BY, and its licence covers the data

Per the bundled `polyVERSE-GTRC-GENERAL-PUBLIC-USE-LICENSE.txt`: **GTRC General
Public Use License**, rights holder Georgia Tech Research Corporation, and the
licence **defines the Program to include code, data and documentation.**
Derivatives must be made available at no charge under the same licence and may
not be sold for commercial gain without a separate GTRC agreement.

**Every polyVERSE-derived number in this project inherits that** — the solvent
diffusivity set, chain bandgap, injection barrier, ionisation potential, electron
affinity, atomization enthalpy. For a platform that may ship, this is a decision
input rather than a technical note.

Clean by comparison: **PolyMetriX Tg is CC BY 4.0** (Zenodo 10.5281/zenodo.14980914),
OPoly26 and OMersBench are CC BY 4.0, VIPEA is MIT and byte-verified to a pinned
commit. The live IP question on our own files remains the **390 DIPPR rows inside
`VP_QR.sdf`** via Daubert & Danner 1989.

### Three polyVERSE corrections

**Ionisation potential and electron affinity are DFT**, stated in the deposit's
own README: "Ionization energy (eV): DFT calculated". Our records had them as
experimental. 370 and 368 rows, 51 fluorinated each.

**The sorption half of the diffusivity claim is false.**
`master_uptake_sorption_dataset.csv` has **no experimental selector, no
simulated selector and no source column — zero per-row provenance** — and **140
of its 2,277 polymer SMILES fail to parse.** Only 8 unique fluorinated polymers.
The diffusivity file is genuinely excellent and the claim stands there: the two
selectors are exactly complementary, 2,421 experimental against 623 simulated,
**266 fluorinated rows of which 214 are experimental across exactly 12 unique
fluorinated polymers**, 208 of the 214 from one upstream study.

**NCOMMS containment confirmed exactly** — the standalone file is 2,045 rows,
identical to the master's `source == ncomm(2023)` count. It must not be added as
independent.

---

## 9. A flag the auditor raised against me, and the answer

The auditor notes that the PolyOmics and OpenPoly figures quoted through these
rounds — 3,817 fluorinated, 942 unparseable SMILES, 42 columns, 1,576
fluorinated — were originally REPORTED and "acquired a VERIFIED patina across
rounds", since both datasets are HuggingFace-hosted and every agent session has
been blocked from HuggingFace.

**The flag is right about the agents and wrong about the figures.** Those counts
were verified directly on Nate's machine with RDKit substructure classification:
PolyOmics 5,810 rows / 3,995 unique SMILES / 3,817 fluorinated / 942 parse
failures, and OpenPoly 13,116 rows / 12,804 unique PSMILES / 1,576 fluorinated /
151 at C4+. The script is `26_verify_polymer_assets.py` and the output is in
`reports/`. The agent could not see that because it runs in a separate sandbox.

The same applies to ThermoML: no agent could reach it, and the sweep is running
locally against the 11,923 extracted XML files with the archive's SHA-256
verified against the NIST record.

**The general lesson stands, though, and is worth keeping:** a count that
travels between briefs without its tier attached will drift upward in apparent
certainty. Every number in a brief from here carries where it was verified.
