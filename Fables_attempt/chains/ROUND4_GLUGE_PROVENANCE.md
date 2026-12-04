# The Glüge weighting, by evidence type. And Supplement_2 is the file we should have been using.

2026-11-25, round 4. Mined from files already on disk — no downloads, per Rule 9.
Script `Fables_attempt\audit3\32_gluge_deep.py`.
Outputs `32_gluge_usetype_by_category.csv`, `32_supplement2_sheets.csv`.

---

## 1. The headline: 42 analytical detections in the whole workbook, and all 42 are in one category

| Use Type | Rows | Share |
|---|---|---|
| **P** — identified in a patent | **1,224** | 41.4% |
| **U** — reported use, or no reference | **1,083** | 36.6% |
| **A** — **analytically detected in a product** | **42** | **1.4%** |
| blank or other | **831** | **28.1%** |
| total | 2,959 | |

**Every one of the 42 analytical rows is in `Paper and Packaging`. The other 61 categories
contain zero.**

So the ranking the project has used to decide what matters is built almost entirely on
patent mentions and unreferenced assertions. The authors say as much themselves — *"only
some of the PFAS included in patents currently are likely used on the market"* — and
**Paper and Packaging is the only category where anyone has actually measured PFAS in the
product.**

A correction to my own earlier number: I reported **A = 22** from a crude single-letter cell
scan. Parsing the `Use Type` column properly gives **42**. The earlier figure was wrong and
undercounted.

### 28% of rows carry no evidence flag at all, and it is worst where it matters most

**Fire-fighting foam, the heaviest category at 363 rows, has 266 of them (73%) unflagged.**
Floor covering 50 of 96. Sport article 38 of 79. Leather 38 of 64. Apparel 20 of 24. So for
the single biggest category, three-quarters of the evidence base is uncharacterised, and the
flagged remainder is 59 patent rows against 43 reported-use rows.

### Patent-derived fraction swings from 0% to 100%, and that is a real distinction

| Overwhelmingly patent-mined | | Entirely reported-use, no patents |
|---|---|---|
| Metallic and ceramic surfaces | **100.0%** (17/17) | Tracing and Tagging 0% |
| Optical devices | 91.5% | Apparel 0% |
| Antifoaming agent | 88.9% | Machinery and equipment 0% |
| Photographic industry | 88.7% | Wire and cable insulations 0% |
| Glass | 85.0% | Stone, concrete and tile 0% |
| Pharmaceuticals | 84.2% | Fingerprint development 0% |
| Dispersions | 83.3% | Particle physics 0% |
| Printing (inks) | 76.6% | Water and effluent treatment 0% |
| Oil and gas industry | 75.5% | Conservation of books 0% |
| Semiconductor industry | 70.6% | Aerosol propellants 0% |
| Medicinal utensils | 69.6% | Watchmaking industry 0% |
| | | Household applications 0% |

**These are two different kinds of evidence and they should not be summed into one weight.**
A category at 100% patent-derived is a list of what someone claimed in a filing; a category
at 0% patent is a list of uses someone reported without a citation. **Metallic and ceramic
surfaces — which a round-1 sweep overturned from dead on the strength of its record count —
is 17 of 17 patent rows with no reported use and no detection anywhere.**

**Recommendation: report P / U / A / unflagged per category rather than a single row count,
and never rank on the raw total again.** The three-column version is in
`32_gluge_usetype_by_category.csv`.

---

## 2. The double-counting worry was overblown — measured, not assumed

Pair overlap by shared CAS:

| Pair | CAS each | Shared | Jaccard |
|---|---|---|---|
| Electronic industry / Electronic devices | 47 & 20 | **13** | **0.241** |
| Air conditioning / Refrigerant systems | 2 & 26 | 2 | 0.077 |
| Production of plastic & rubber / Plastic and rubber | 44 & 22 | 4 | 0.065 |
| Plastic and rubber / Resins | 22 & 7 | 1 | 0.036 |
| Textile production / Textile and upholstery | 5 & 80 | 1 | 0.012 |
| **Pharmaceutical industry / Pharmaceuticals** | 6 & 15 | **0** | **0.000** |

**Only one pair shares meaningfully, and Pharmaceutical industry / Pharmaceuticals shares
nothing at all.** The consolidation agent was right that four of five are the paper's
deliberate industry-branch-versus-product axis rather than synonym duplication — and now
there are numbers behind it. **Collapsing them would lose information, not remove
double-counting.**

## 3. Uses per substance is 1.678, not 2.2 and not 2.33

| Appears in | Substances |
|---|---|
| **1 category** | **1,036** of 1,273 (81%) |
| 2 | 94 |
| 3 | 42 |
| 4 | 26 |
| 5 | 18 |
| 6–10 | 29 |
| 11–15 | 19 |
| 17 / 20 / 22 | 1 each |
| **37 categories** | **1 substance** |

**Mean categories per substance: 1.678.** The project's 2.2 (and my corrected 2.332) were
*rows ÷ substances*, which counts multiple rows for the same substance inside one category.
The number that means "how many uses does a PFAS have" is **1.678**, and the modal answer is
**one**. The authors flag why: *"The reason why so many PFAS have only one identified use
may be that not all the uses were identified for all PFAS."*

---

## 4. Supplement_2 is substantially richer than Supplement_3, and nobody had opened it

**16 sheets, 2,827 rows, 1,734 distinct CAS, and 13 of 16 sheets carry a `Structure`
column.** Organised by PFAS structural class rather than by use.

| Sheet | Rows | Distinct CAS | Structure col |
|---|---|---|---|
| **Fluorotelomer-based** | **743** | **532** | yes |
| **PASF-based** | **567** | **372** | yes |
| **PFAAs** | **269** | **207** | yes |
| Other Nonpolymers | 178 | 138 | yes |
| Per- and polyfluoroalkyl ether | 165 | 133 | yes |
| PACF-based | 133 | 86 | yes |
| Fluoropolymer | 116 | 53 | **no** |
| Overview | 109 | 0 | no |
| Cyclic PFAS | 106 | 37 | yes |
| Non-polymers_Polymers | 105 | 46 | yes |
| Aromatic with fluorinated side-chain | 76 | 53 | yes |
| Side-chain fluorinated polymers | 66 | 52 | yes |
| Hydrofluoroether | 26 | 20 | yes |
| PFPIA-based | 12 | 5 | yes |
| Perfluoropolyether | 1 | 0 | yes |
| **References** | **155** | — | — |

### The column set, and why it is the better file

`Acronym` · `Name` · `Reference name` · **`Structure`** · **`Chemical formula`** ·
`Mol. mass for MS [g/mol]` · `CAS No.` · `Reference CAS No.` · **`Trade name`** ·
**`Included in OECD list?`** · **`Function` · `Reference`** — and the `Function`/`Reference`
pair **appears twice on most sheets**, i.e. a substance can carry more than one function
assignment, each with its own citation key.

Four things this gives the project that Supplement_3 does not:

1. **`Chemical formula` on every sheet.** Fluorine count comes straight off the formula —
   no CAS→structure resolution step, no salt or mixture losses. **This is the cheapest nF
   source in the project and it covers 1,734 substances.** Formula-derived, so it must be
   labelled as such rather than as substructure-derived.
2. **`Function` paired with `Reference`, per row, twice over.** This is the per-assignment
   provenance Supplement_3 lacks entirely — and `Function` is the field that says *what the
   PFAS does*, which is the first question of the whole function chain.
3. **`Trade name`.** The bridge the replacement-structures sweep needed: product lists had
   trade names and no structures, and this file maps trade names to CAS and formula.
4. **A 155-entry `References` sheet with citation keys**, so a function assignment can be
   traced to its source. Supplement_3 has no reference column at all.

**1,734 distinct CAS here against 1,273 in Supplement_3** — so the substance-keyed file is
461 substances larger than the use-keyed one.

---

## 5. What to do next, all of it local

- **Parse Supplement_2's `Function` column.** It answers "what does PFAS do there" directly,
  per substance, with a citation key — which is the function chain's Q1 and Q2 from the
  authors rather than from us.
- **Count fluorine from `Chemical formula`** across 1,734 substances. One pass, no network.
- **Join `Trade name` against the replacement product lists** (CARB/SCAQMD fume suppressants,
  GreenScreen foams) that had no structures.
- **Re-rank categories on P / U / A / unflagged** rather than raw rows.
- **Do not re-fetch anything.** Both workbooks are on disk at
  `%USERPROFILE%\Downloads\ke and.xlsm` (Supplement_3, mangled filename) and
  `%USERPROFILE%\Downloads\NIHMS1650485-supplement-Supplement_2.xlsm`.
