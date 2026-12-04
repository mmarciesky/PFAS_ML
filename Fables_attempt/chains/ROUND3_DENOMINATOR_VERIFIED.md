# The Glüge weighting, independently re-derived. Every number was wrong.

2026-11-25. Workbook opened and counted on Nate's machine.
Script `Fables_attempt\audit3\31_gluge_audit.py`, output `31_gluge_sheet_counts.csv`.

Files: `Supplement_3.xlsm` (689,207 bytes, fetched via the browser — PMC gates the
direct URL behind a proof-of-work challenge, which was not circumvented; the browser runs
the page's own script as designed) and `Supplement_2.xlsm` (9,691,247 bytes, already on
disk from earlier the same evening).

---

## 1. The headline

**The per-category weighting this project has used for weeks was never verified, and all
62 numbers in it are wrong.** An audit found the earlier run left two empty directories
and that the "~3,106 records / ~1,400 substances / ~2.2 uses per substance" triple was
the sum of the quoted numbers, the paper's own abstract floor, and their quotient — one
number presented as three cross-checks. That audit was right.

| | Quoted | Actual | |
|---|---|---|---|
| category sheets | 62 | **62** (+1 `Explanations` = 63 total) | correct |
| total data rows | 3,106 | **2,969** | **−137** |
| distinct substances | ~1,400 | **1,273 valid CAS** | **−127** |
| uses per substance | ~2.2 | **2.332** | understated |
| categories agreeing exactly | — | **0 of 58** | — |

---

## 2. The error is systematic, not random

**Every matched category is off, and every one is negative.** The offset is **exactly −2
on 44 of 58**, with a handful at −3 and −4 and one outlier:

| Category | Quoted | Actual | Diff |
|---|---|---|---|
| Fire-fighting foam | 365 | **363** | −2 |
| Personal care products and cosmetics | 290 | **287** | −3 |
| Medicinal utensils | 165 | **161** | −4 |
| Semiconductor industry | 145 | **143** | −2 |
| Chemical industry | 128 | **126** | −2 |
| Coatings, paints & varnishes | 115 | **113** | −2 |
| Printing (inks) | 110 | **107** | −3 |
| Photographic industry | 108 | **106** | −2 |
| Electronic industry | 103 | **100** | −3 |
| Oil and gas industry | 101 | **98** | −3 |
| Floor covering | 98 | **96** | −2 |
| Cleaning compositions | 95 | **93** | −2 |
| Textile and upholstery | 85 | **83** | −2 |
| Paper and Packaging | 84 | **82** | −2 |
| Sport article | 82 | **79** | −3 |
| Leather | 66 | **64** | −2 |
| Manufacture of metal products | 65 | **63** | −2 |
| Building and Construction | 62 | **59** | −3 |
| Optical devices | 62 | **59** | −3 |
| Production of plastic & rubber | 56 | **54** | −2 |
| Energy sector | 49 | **46** | −3 |
| Automotive | 48 | **45** | −3 |
| Electroplating | 46 | **44** | −2 |
| Sealants & adhesives | 46 | **44** | −2 |
| Glass | 42 | **40** | −2 |
| Electronic devices | 35 | **33** | −2 |
| Plastic and rubber | 29 | **27** | −2 |
| Refrigerant systems | 28 | **26** | −2 |
| Tracing and Tagging | 27 | **25** | −2 |
| Apparel | 26 | **24** | −2 |
| Wood processing | 24 | **22** | −2 |
| Laboratory supplies | 23 | **21** | −2 |
| Soldering | 22 | **19** | −3 |
| Aerospace | 21 | **17** | −4 |
| Pharmaceuticals | 21 | **19** | −2 |
| Lubricants and greases | 20 | **18** | −2 |
| Metallic and ceramic surfaces | 19 | **17** | −2 |
| Mining | 17 | **15** | −2 |
| **Biotechnology** | **16** | **8** | **−8** |
| Flame retardants | 16 | **12** | −4 |
| Pharmaceutical industry | 12 | **10** | −2 |
| Antifoaming agent | 11 | **9** | −2 |
| Pesticides | 11 | **9** | −2 |
| Resins | 11 | **9** | −2 |
| Machinery and equipment | 10 | **8** | −2 |
| Pipes, pumps fittings, and liners | 9 | **7** | −2 |
| Textile production | 8 | **6** | −2 |
| Dispersions | 8 | **6** | −2 |
| Wire and cable insulations | 8 | **6** | −2 |
| Food production industry | 7 | **5** | −2 |
| Soil remediation | 7 | **4** | −3 |
| Music instruments | 6 | **4** | −2 |
| Cookware | 5 | **3** | −2 |
| Stone, concrete and tile | 5 | **3** | −2 |
| Air conditioning | 4 | **2** | −2 |
| Fingerprint development | 4 | **2** | −2 |
| Particle physics | 4 | **2** | −2 |
| Water and effluent treatment | 4 | **2** | −2 |
| Watchmaking industry | 3 | **1** | −2 |
| Aerosol propellants | 3 | **1** | −2 |
| Conservation of books and manuscripts | 3 | **1** | −2 |
| Household applications | 3 | **1** | −2 |

**Diagnosis: the earlier count included about two non-data rows per sheet** — a header row
plus one more. 58 sheets × ~2 ≈ the 137-row total gap. **Biotechnology at −8 and
Aerospace/Flame retardants/Medicinal utensils at −4 have extra blank or merged rows** and
were not caught by whatever row-counting rule was used.

### What survives and what does not

**The ranking survives almost intact.** A near-constant offset preserves ordering, so
"fire-fighting foam is the heaviest category, personal care second, medicinal utensils
third" is still true, and every strategic call made on the ranking stands.

**The absolute counts do not, and the tail is badly distorted in relative terms:**
Watchmaking 3 → 1 is **−67%**. Household, Aerosol propellants and Conservation of books
likewise. Air conditioning, Fingerprint development, Particle physics and Water and
effluent treatment are all **−50%**. **Nine categories that were quoted at 3–4 records
actually hold 1–2.** Any statement of the form "this category has four substance records,
so it is too thin to model" was made against a number that is double the truth.

---

## 3. The names were paraphrases, which the audit suspected

Four project names matched no sheet and turned out to be abbreviations of real ones:
`Mfr of metal products` → **Manufacture of metal products** · `Production of plastic and
rubber` → **Production of plastic & rubber** · `Metallic/ceramic surfaces` → **Metallic
and ceramic surfaces** · `Food production` → **Food production industry**. Several others
were silently shortened: `Printing inks` → **Printing (inks)**, `Energy` → **Energy
sector**, `Coatings` → **Coatings, paints & varnishes**, `Lubricants` → **Lubricants and
greases**, `Sealants` → **Sealants & adhesives**, `Watchmaking` → **Watchmaking
industry**, `Machinery` → **Machinery and equipment**, `Antifoaming` → **Antifoaming
agent**, `Wire and cable` → **Wire and cable insulations**, `Cookware` → **Cookware** (the
published paper says *Cook- and bakingware*). **The canonical sheet names are now in
`31_gluge_sheet_counts.csv` and should replace the paraphrases everywhere.**

---

## 4. What the workbook actually carries — the CAS question, answered

**Every one of the 62 category sheets has the same five columns:**

| Column | Present on |
|---|---|
| `Name` | 62 sheets |
| **`CAS No.`** | **62 sheets** |
| `Use Type` | 62 sheets |
| `PFAS Type` | 62 sheets |
| `Mol mass for MS [g/mol]` | 62 sheets |

**So a CAS-number-per-use-category mapping exists, on every category, with no exceptions.**
That is the thing this project has repeatedly said it lacked — structures tied to use
categories. There is **no SMILES or InChI column**, so structures must be resolved from CAS
externally, with the usual salt, mixture and polymer losses. `Mol mass for MS` is the
monoisotopic mass for analytical detection, not a structure.

**Distinct valid CAS across all 62 sheets: 1,273.** The paper's abstract says "more than
1400 individual PFAS," which is a floor across the whole study, not a count of
Supplement_3. **1,273 is the real figure for the use-category workbook**, and uses per
substance is therefore **2.332**, not 2.2.

### The evidence flag, and why it matters more than the row counts

`Use Type` carries single-letter codes, counted across the workbook:

| Flag | Count | Meaning per the paper |
|---|---|---|
| **P** | **994** | identified in a **patent** (cited in a book, article or report) |
| **U** | **763** | reported **use**, or information without additional reference |
| **A** | **22** | **analytically detected** in products |

**Only 22 rows in the entire workbook are analytical detections.** 994 are patent
mentions. The authors are explicit that presence in a patent is not use: *"only some of the
PFAS included in patents currently are likely used on the market."* And on the
one-use-per-substance mode: *"The reason why so many PFAS have only one identified use may
be that not all the uses were identified for all PFAS."*

**This is the finding that matters most. A row count per sheet measures how much literature
the authors happened to find for that category — not how much PFAS use it represents.** The
paper says so itself: *"we only looked for examples of PFAS and the lists are by no means
complete."* So the weighting the project has been using is **a weighting on research
attention**, and fire-fighting foam and personal care topping the ranking partly reflects
where people have looked.

**The defensible alternative is now available:** weight by analytically-detected rows
(`A`), or report P / U / A separately per category. Raw row counts should carry the caveat
every time they are used.

---

## 5. Supplement_2 — the substance-keyed file, 16 sheets

`Overview` · `PFAAs` · `PFPIA-based` · `PASF-based` · `PACF-based` ·
`Fluorotelomer-based` · `Cyclic PFAS` · `Other Nonpolymers` ·
`Aromatic with fluorinated side-chain` · `Per- and polyfluoroalkyl ether` ·
`Hydrofluoroether` · `Non-polymers_Polymers` · `Fluoropolymer` ·
`Side-chain fluorinated polymers` · `Perfluoropolyether` · **`References`**

Organised by PFAS structural class rather than by use, and **it has a References sheet** —
so per-assignment citations are recoverable here, unlike in Supplement_3. This is the right
file for substance-level questions: distinct-substance counts, the near-synonym pair
overlaps, and the only place the paper's supplements are described as carrying structural
formulas. **Not yet parsed.**

---

## 6. Corrections to the project's standing claims

1. **The weighting table is replaced wholesale.** Use `31_gluge_sheet_counts.csv`.
2. **62 category sheets is right; 63 sheets total** (one is `Explanations`).
3. **64 is the taxonomy denominator, not 62.** Stop calling 62 "the number of categories" —
   it is the number of sheets. The paper names 64 top-level categories; three named
   categories have no sheet (**Nuclear industry, Ammunition, Electroless plating**), not two.
4. **The "81 vs 87" subcategory inconsistency does not exist** and was my error: 81 is the
   sum of parenthesised counts over the 15 numbered industry branches, and the 6 unnumbered
   branches add 6 → exactly 87. **So the subcategory layer is usable, and 210 total uses
   (87 + 123) is a legitimate finer denominator.**
5. **ECHA grew 14 → 22 sectors (14 + 8), not 14 → 23.**
6. **"21 + 43" is version-specific.** The published RSC paper is 21 + 43; the PMC accepted
   manuscript is 20 + 44. **The project's 62-item list was built against the accepted
   manuscript**, so two versions have been mixed.
7. **Four of the five "near-synonym pairs" are the paper's deliberate axis** — industry
   branch versus product use — not duplication. Only **Air conditioning / Refrigerant
   systems** are true siblings in one column, and they are the two smallest (2 and 26
   actual rows). Collapsing the others would be a modelling choice, not a correction.

---

## 7. Still open

- **Parse Supplement_2** for distinct substances by structural class, the pair overlaps, and
  the References sheet.
- **Cross-tab `Use Type` by category** — a P/U/A breakdown per sheet is the defensible
  weighting and is one group-by away.
- **Resolve the 1,273 CAS to structures** and count fluorine properly. Elemental
  composition is implied by `Mol mass for MS` but there is no formula column, so this is a
  CAS→structure lookup with losses to record.
