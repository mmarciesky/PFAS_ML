# Polymer bulk properties — 12 categories (round two)

Returned 2026-11-25. Covers: Production of plastic and rubber · Plastic, rubber
and resins · Pipes, pumps, fittings and liners · Wire and cable insulation ·
Aerospace · Building and construction · Machinery and equipment · Nuclear
industry · Flame retardants · Laboratory supplies · Household applications ·
Music instruments.

Blocked hosts this session: zenodo.org, datadryad.org, khazana.gatech.edu,
polymergenome.org, outgassing.nasa.gov, fire.tc.faa.gov. GitHub clone and PyPI
worked, and PyPI was again the productive route.

---

## Verdicts

| category | verdict | deciding endpoint |
|---|---|---|
| Wire and cable insulation | **PURSUE** (strongest) | intrinsic breakdown via chain bandgap + electron injection barrier; ε′; refractive index |
| Building and construction | **PURSUE** | UV absorption onset + weakest-bond BDE against the 295 nm solar cut-on |
| Production of plastic and rubber | **PURSUE** | CMC / surface tension of the polymerisation aid; C–H BDE for chain transfer |
| Plastic, rubber and resins | **PURSUE** | Tg; solvent sorption and diffusivity; decomposition onset |
| Laboratory supplies | **PURSUE** | analyte wall sorption — logKow is the primary instrument here, not a feature |
| Pipes, pumps, fittings and liners | PURSUE-IF | solvent diffusivity, 12 fluorinated polymers with experimental labels |
| Nuclear industry | PURSUE-IF | radiolytic stability — BDE DIRECT, **no label set exists anywhere** |
| Aerospace | BACKLOG | elastomer Tg rides the Tg acquisition; outgassing is unobtainable |
| Household applications | PURSUE-IF | second consumer of the surfactant data; no work of its own |
| Flame retardants | BACKLOG | LOI and heat release — model fit is good, labels unreachable |
| Machinery and equipment | **DEAD** | friction and wear are not repeat-unit properties |
| Music instruments | **DEAD** | every endpoint collapses to friction, surface energy or play-feel |

---

## The dielectric hole is half-filled, and from an unexpected place

No open fluorinated-counted *polymer* permittivity table exists. But two CRC
compilations bundled inside the MIT-licensed `chemicals` PyPI package give both
halves of the physics with real fluorinated coverage, both **VERIFIED** by
opening the files:

- **Permittivity (dielectric constant) of liquids** — 1,303 compounds,
  **61 fluorinated**, ε from 1.49 to 106.8 across the fluorinated subset
  (CF₄ 1.685 → difluoromethane 53.74 → trifluoroethanol 27.68), with **759
  entries carrying A/B/C/D temperature-fit coefficients** and Tmin/Tmax.
  `github.com/CalebBell/chemicals/raw/master/chemicals/Electrolytes/Permittivity%20(Dielectric%20Constant)%20of%20Liquids.tsv`
- **CRC Handbook organic refractive index** — 4,490 compounds,
  **196 fluorinated**, with measurement temperature.
  `github.com/CalebBell/chemicals/raw/master/chemicals/Misc/CRC%20Handbook%20Organic%20RI.csv`

**What makes this better than it first looks: the pair covers both sides of the
symmetry split.** Permittivity is the Onsager–Kirkwood dipole anchor, where the
dipole model is DIRECT for asymmetric structures. Refractive index gives
ε_∞ = n², which is exactly the symmetric perfluorinated case where the dipole
model is NONE and the governing quantity is electronic polarisability.

These are small molecules, not repeat units — so this is a transfer and
fine-tuning base, not the polymer table we wanted. But it is the first
fluorinated-counted permittivity data in the branch, and "the biggest
substantive hole" should be downgraded accordingly.

## Experimental dipole moments — a validation set for the weakest model

Found in the same package and worth more than the agent's framing suggested. It
flagged these inside a licence warning; they deserve their own line, because the
dipole model has been the thinnest-supported of the seven and both of its
claimed homes are under question:

| compilation | compounds | **fluorinated** | provenance |
|---|---|---|---|
| **NIST CCCBDB** | 424 | **71** | experimental |
| **Poling** | 264 | **50** | experimental |
| Muller | 254 | 10 | experimental |
| `psi4_dipoles.tsv` | 411 | 36 | **COMPUTED** |

**Three experimental dipole compilations with 131 fluorinated entries between
them**, sitting one directory away from a computed file of the same quantity.
That last row is a predictions-as-measurements trap a single directory listing
wide — and the first two rows are a direct external validation set for the
dipole model, which it has never had.

---

## Corrections to our own records

**The "three models on one endpoint" claim was wrong by one model.** The
deposited `charge_injection_barrier.csv` has exactly three columns — `SN`,
`smiles`, `eib` — and the README defines `eib` as the **electron** injection
barrier. The hole barrier is in Kamal et al. (*J. Chem. Phys.* **154**, 174906,
2021) but **not in the open data.** So intrinsic dielectric breakdown reads:
HOMO–LUMO gap **DIRECT** + reduction potential **DIRECT** + oxidation potential
**INDIRECT, no open label.** Still the best-supported fit in the branch; the
claim just needed trimming.

**The Tg range discrepancy is not one.** The agent reports 134.15–768.15 K
against our recorded 155–729 K. Both are right: **ours was the fluorinated
subset, theirs is all 7,367 rows.** Counts agree exactly. Worth stating, because
the 7.9 K noise floor was measured on the fluorinated replicated subset and
should be quoted with the fluorinated range.

**PolyInfo Tg and PolyMetriX Tg are the same data.** 7,208 / 909 against
7,367 / 967 — differing by 2 % in rows and 6 % in fluorinated entries, which is
the signature of two curation passes over one PoLyInfo-derived source, not two
independent measurement campaigns. **Do not add them. Do not treat 909 as
independent corroboration of 967.**

**New defect: polyVERSE melt viscosity.** 22 of 89 SMILES fields hold **two
comma-joined PSMILES strings in a single cell** — copolymers smuggled into a
homopolymer column — affecting **579 of 1,959 rows**, every one failing RDKit
parsing silently. Same class of defect as the de-chlorinated bath-permeability
deposit. Already BACKLOG; this makes it worse.

**Licence flag on the whole PyPI route.** `chemicals` is MIT-licensed *code*,
but the permittivity, refractive-index, dipole and Hansen tables are
compilations of CRC, Poling and literature data. **Code licence is not data
licence.** All four marked UNCERTAIN pending a decision.

---

## Building and construction needs no new data

The clearest route-neutral reframing of the sweep. The incumbent criterion is
QUV hours and ΔE colour retention — an accelerated-test grade fluoropolymers
were effectively defined into. The honest criterion is physical: **does the
chromophore absorb above the 295 nm terrestrial solar cut-on, and is the weakest
backbone bond stronger than the absorbed photon?** That cut-on is about
**97 kcal/mol**, which sits inside the BDE model's 48.6–188.4 kcal/mol range.

So the label set is already in hand: **4,615 C–F and 3,936 C–C rows**, and the
comparison is a threshold on the model's own output rather than a new
regression. This category was lost in round one purely by searching "QUV hours".

## Nuclear is the category that justifies the thin part of the training set

The operative industry rule for UF₆ and elemental-fluorine service is the binary
"fully fluorinated, no C–H bonds" — a crude binarisation of "the weakest C–H
BDE is below the fluorine-abstraction threshold." **The 748 C–H rows across 242
parents, which we have been treating as the model's weak spot, are precisely the
rows that rule turns on.** Gas and Water solvents both present.

But the label side is empty. No open, structured, SMILES-keyed radiation-
tolerance dataset exists. The IAEA has an **active coordinated project announced
in 2026** to build a polymer irradiation model and nothing is deposited yet.
US DOE and OSTI items are single-material reports, not tables. So this ships as
a screen validated only on the parent-level holdout, or not at all.

---

## Three clearest dead ends

**Music instruments — dead structurally.** Valve lubricants, key bushings,
coated strings, tuning-slide tape. Every endpoint collapses to friction and wear
(settled dead: counterface, load, PV, filler, transfer-film formation), to
surface energy (settled low-value: perfluorinated surfaces converge on
18–20 mN/m, below measurement scatter), or to perceptual play-feel. No open
data, none plausible at that market size. **Record it as covered-and-dead with
the reason so it stops reappearing as "absent" in the next sweep.**

**Flame retardants — the model fit is good and the data is not there.** The
incumbent is a molar group-contribution method with 40+ groups including
explicit CF₂ and CF₃ terms, r = 0.96 at ±15 %, some groups fitted from a single
polymer — genuinely weak, so the ML argument is strong. But the only asset worth
having, Walters & Lyon's heat-release and LOI table in FAA report
DOT/FAA/AR-01/31, is behind a blocked host and has never been digitised. The
best modern substitute is **56 flame retardants in one epoxy matrix** giving 163
LOI points — formulation-level, not repeat-unit, deposited nowhere, and with
essentially zero fluorinated content.

**polyVERSE ROP enthalpy and AM_hardness — both zero.** Ring-opening
polymerisation enthalpy looked ideal for the plastics category: 459 rows, 193
polymers, per-row source — and **0 fluorinated, verified on both the polymer and
monomer SMILES columns.** AM_hardness (56,820 rows) has **no SMILES column at
all**; it is keyed by inorganic alloy composition. Also near-dead: polyVERSE
electrical conductivity, 398 rows / 226 polymers / **7 fluorinated**.

---

## Other verified counts

| dataset | rows | unique polymers | **fluorinated (nF>0)** | provenance |
|---|---|---|---|---|
| polyVERSE solvent diffusivity | 3,044 | 154 | **31 polymers / 266 rows** | **per-row** exp/sim flags: 2,421 exp, 623 sim; of the fluorinated rows **214 experimental across 12 polymers** |
| polyVERSE solvent sorption | 2,277 | 46 | **8** | same per-row flags |
| polyVERSE chain bandgap | 4,209 | 4,209 | **282** | DFT, dataset-level only |
| polyVERSE electron injection barrier | 1,826 | 1,826 | **190** | DFT, dataset-level only |
| polyVERSE cohesive energy density | 294 | 294 | **43** | MD |
| polyVERSE melt viscosity | 1,959 | 89 | **12** | per-row `Source`, 84 values — good provenance on a defective set |
| SurfPro | 1,503 | 1,503 | **51** | **per-row, per-endpoint DOI columns** — the best provenance in the branch; 150 distinct CMC references |
| Hansen (Ruben/Manuel, in `chemicals`) | 1,211 | — | **67** | dataset-level |
| Hansen (Alshehri, in `chemicals`) | 888 | — | **38** | dataset-level |

The polyVERSE NCOMMS subsets are **contained in** the master files via
`source == ncomm(2023)` — do not add them as independent.

**polyVERSE is GTRC General Public Use Licence — non-commercial, redistribution
must be free and under the same terms. SurfPro is CC BY-NC-SA 4.0 —
non-commercial and share-alike.** Between these two and the `chemicals` data
tables, the licence question now touches most of the branch's best data.

---

## Could not reach

- `fire.tc.faa.gov/pdf/01-31.pdf` — Walters & Lyon heat-release and LOI table
- `outgassing.nasa.gov` — NASA TML/CVCM database; note it is **trade-name keyed
  with no structure field**, so it gives no SMILES→TML mapping even when reached
- `datadryad.org/dataset/doi:10.5061/dryad.5ht3n` — the 1,073-polymer DFT set
- `khazana.gatech.edu` and `polymergenome.org` — the only live homes of the
  1,073-polymer electronic and ionic permittivity table; web-query only regardless
- `zenodo.org/records/14980914` — PolyMetriX v1 source table with the per-row
  provenance columns (we have this one; pulled earlier from record 15210035)
- AIP DOI 10.1063/5.0152195 supplementary material — the 163-point LOI set, no
  file URL published
