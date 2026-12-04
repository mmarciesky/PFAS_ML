# DST-SurfDB opened: the endpoint that "does not exist" exists, and it points the other way

Round 2, fetched and counted from Nate's machine 2026-11-25. Everything below is
**VERIFIED** — file opened, counted with RDKit substructure, no regex.

Deposit: **Dynamic Surface Tension Database of Surfactants (DST-SurfDB)**,
Zenodo `10.5281/zenodo.21118257`, **CC BY 4.0**, published 2026-07-02.
Rubtsov, Soboleva, Rudenko, Mitrofanov, Korolev, Protsenko — Lomonosov Moscow State University.
File `dst_surfactants_database.json`, 1,548,236 bytes,
SHA-256 `A9AEA824E3C5ACDAC0FB2A706B0B06D35A1464C7B14AE80E1AC5A18EF4CE1BFE`.
Local copy: `Fables_attempt\audit3\dst_surfactants_database.json`.

---

## 1. Why this matters before any number

**Two independent round-1 agents said this endpoint had no dataset anywhere.**

- The industrial/process agent made dynamic surface tension the **decision-maker** for
  Photographic (P1) and listed DST-SurfDB as REPORTED, unopened.
- The surfaces agent made it the **decision-maker for floor covering (98 substance
  records, the heaviest category in its branch) and textile-production padding liquors**,
  and wrote: "no public DST dataset was reachable… **REAL, dataset gap, and the gap is on
  the single heaviest category.**"
- The bio/formulation agent listed it at **number 5 in "where no replacement route exists
  at all"**: *"Dynamic surface tension below ~22 mN/m at 10–100 ms — siloxanes reach the
  equilibrium value and fail the kinetic one. This is the clearest quantified PFAS-free
  failure in my branch and the endpoint for it does not exist in any dataset."*

It exists, it is open-licensed, it has canonical SMILES, a source DOI on every row and
the measurement method on every row. **The gap was a reachability artefact of the agent
sandboxes, not a property of the literature.**

---

## 2. Rule 4 — three numbers

| | |
|---|---|
| DST series (records) | **979** |
| distinct compounds (canonical SMILES) | **233** |
| distinct source DOIs | **143** |
| individual measured (age, tension) points | **19,148** |
| unparseable SMILES | **0** |

Inflation is **82× from compounds to points**. Anyone quoting "19,148 dynamic surface
tension measurements" is quoting 233 compounds. Span 1959–2024.

## 3. Rule 2 — fluorine, and it is the mirror image of every other corpus

| | |
|---|---|
| compounds with nF>0 | **22 of 233 (9.4%)** |
| PFAS-like (CF₂–CF₂ substructure) | **22** |
| lightly fluorinated | **0** |
| compounds at nF ≤ 3 | **0** |

**Every single fluorinated compound in this deposit is PFAS-like. There is no
low-fluorine end at all** — nF runs from 9 to 29. This is the opposite of the
`chemicals` surface-tension union (55 fluorinated, 30 at nF ≤ 3) and the opposite of
HSP_SMILES.csv (65 fluorinated, 44 at nF ≤ 3). **The two assets are complementary, not
redundant**: one has the kinetics and no low-fluorine molecules, the other has
low-fluorine molecules and no kinetics.

Longest perfluoroalkyl chain: C2 × 7 · C3 × 5 · C4 × 2 · C6 × 2 · C7 × 3 · C8 × 3.
The C2 and C3 entries are PFPE/HFPO-type ether chemistries, not short-chain telomers.

Fluorinated subset, three numbers: **47 series / 22 compounds / 11 DOIs / 973 points.**
Temperature span 20–45 °C. Method: MBP 37, BSA 10 — **no other technique**.

## 4. Rule 1 — five of fourteen fields are not measurements

Populated on **979 of 979 rows**, i.e. with no exceptions and no flag distinguishing them:

- `gamma_solvent`, `gamma_equilibrium`, `relax_time`, `shape_factor`, `t_derivatives`

All five are **Hua–Rosen equation fit outputs** (J. Colloid Interface Sci. 1988, 124(2),
652–659), per the depositors' own description. Measured: `lifetime_`, `tension_`,
`temperature`, `concentration`, `method_type`, `doi`.

**So this is a single-file instance of the trap this project keeps finding — measured and
model-derived values side by side in the same row with no per-row flag.** Here the
depositors document it honestly in prose, which is better than most, but a naive loader
that trains on `gamma_equilibrium` is fitting an empirical equation's parameter, not an
observable.

**Sampling property, stated by the depositors:** only series the Hua–Rosen equation
describes to within **2.0 mJ/m² mean absolute deviation** were retained. The corpus is
therefore **selected for fittability**. That is not an error — it is a sampling
restriction of exactly the kind the round-1 bio/tox agent proposed as a fourth death
category, and it has a direct consequence below.

---

## 5. The kinetic-window test, and the correction

A first pass took `min(tension)` over each whole series and found 23 series below
22 mN/m. **That test was wrong and the number should not be used.** The minimum of a DST
curve is its equilibrium tail, so a slow surfactant that eventually gets low would pass a
test about speed. The claim under examination is specifically about the **10–100 ms
window**, so only points with surface age inside 0.010–0.100 s may be scored.

Rerun on the window alone:

| | |
|---|---|
| series with **any** point in 10–100 ms | **523 of 979** |
| series with **no** point in the window | **456 (47%)** |

**Nearly half the deposit cannot speak to the kinetic question at all.** A dynamic
surface tension database is not automatically a database of the millisecond regime.

Inside the window:

| | fluorinated | non-fluorinated |
|---|---|---|
| series | **20** | **503** |
| best (lowest) window tension | **37.14 mN/m** | **26.55 mN/m** |
| median window tension | 65.86 mN/m | 60.53 mN/m |

Series reaching below a threshold **inside the window**:

| threshold | fluorinated | non-fluorinated |
|---|---|---|
| < 30 mN/m | **0** | 1 |
| < 25 mN/m | 0 | 0 |
| < 22 mN/m | **0** | **0** |

### What this actually says

**Nobody reaches 22 mN/m in the 10–100 ms window — fluorinated or not.** The target the
round-1 claim treats as the PFAS-only capability is not demonstrated by any surfactant in
the largest dynamic-surface-tension compilation that exists.

And the ordering runs the other way from the claim: **the best fluorinated series in the
window is 37.14 mN/m while the best non-fluorinated is 26.55 mN/m.** A fluorosurfactant's
advantage is a low *equilibrium* surface tension; its molecules are bulky and diffuse
slowly, so it pays a kinetic penalty. That is consistent with why the photographic
patents specify coating-aid performance qualitatively and never tabulate a millisecond γ.

**I am not claiming the reverse of the round-1 claim.** Three reasons to hold it at
REPORTED, not VERIFIED:

1. **n = 20 fluorinated series in the window, from at most 11 references.** Far too thin
   to establish a population ordering.
2. **The fittability filter cannot be separated from failure.** A fluorosurfactant whose
   DST curve is poorly described by Hua–Rosen was dropped from the deposit. "Fails the
   kinetic test" and "was excluded because its curve did not fit" are indistinguishable
   here.
3. **47% of series have no window point**, and which series got measured at short ages is
   itself a choice made by 143 different authors for their own reasons.

**The honest verdict: the round-1 claim that a sub-22 mN/m kinetic capability is
PFAS-exclusive is NOT SUPPORTED by the only dataset that could test it, and the weak
evidence available points the opposite way. Treat the claim as retracted pending
measurement, not as reversed.**

---

## 6. What this changes

**Endpoint status changes from "dataset gap" to "dataset in hand, thin on the PFAS side":**

- Photographic **P1** — decision-maker. 20 fluorinated series in the kinetic window.
- Floor covering and textile production **E11.3** — decision-maker for a 98-record
  category. Same 20 series.
- Antifoaming **A3** — γ_AG(t) at foam-film lifetime. Same.
- "No replacement route exists" item 5 — **withdrawn**, see above.

**Modelling target that is actually buildable today:** not a single γ value but the
**Hua–Rosen parameter triple (γ_equilibrium, relax_time, shape_factor) per compound**,
or the window-interpolated γ at a fixed surface age. 233 compounds, 979 series, per-row
method and DOI, CC BY 4.0. The fluorinated subset is 22 compounds — a validation slice,
not a training set, and it must be reported as such.

**The complementarity to record:** DST-SurfDB has kinetics and zero low-fluorine
molecules; the `chemicals` pure-liquid union has 30 compounds at nF ≤ 3 and no kinetics;
HSP_SMILES.csv has 44 at nF ≤ 3 and no surface tension at all. **No single asset covers
both the low-fluorine end and the kinetic regime, and that is the real gap** — narrower
and more actionable than "no DST dataset exists."

---

## 7. Also fetched this round

- **NICEATM LLNA skin-sensitisation database** — `niceatm_llna.xls`, 367,616 bytes,
  from `https://ntp.niehs.nih.gov/iccvam/methods/immunotox/niceatm-llnadatabase-23dec2013.xls`.
  The file that settles skin sensitisation; **not yet parsed.**
- **NIST Solution Kinetics Database SRD 40 landing page** — `nist_solkin_home.html`,
  10,512 bytes, from `https://kinetics.nist.gov/solution/`. Reachable from this machine
  and refused to every agent sandbox. This is the aqueous rate-constant compilation the
  six-category oxidation family needs. **Query interface not yet exercised.**

### Still unreached, with exact URLs

- **FAA Technical Note 97-8** (47 polymers, heat of combustion, PTFE 6.68 vs PE 47.74
  kJ/g) — `https://www.fire.tc.faa.gov/pdf/97-8.pdf` returns **503**;
  `https://apps.dtic.mil/sti/tr/pdf/ADA335499.pdf` returns **403**. Needed for family F5.
- **UNSW BDE deposit** DOI `10.26190/UNSWORKS/31135` — `https://handle.unsw.edu.au/1959.4/104872`
  returns **404**. The handle in a round-1 report was `http://hdl.handle.net/1959.4/104872`;
  the per-file URLs remain unknown.

---

## 8. Method note worth keeping

The PowerShell `$`-stripping failure recurred for the **fourth** time this project, on an
inline `Invoke-WebRequest` loop. The rule is already written down and was broken anyway:
**every PowerShell command with a `$` in it goes into a `.ps1` file and is run with
`-File`.** No exceptions, including one-liners.
