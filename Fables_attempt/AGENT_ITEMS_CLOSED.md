# Open items closed after the four agent sweeps

All four agents were refused egress to the hosts holding their key files
(`zenodo.org`, `huggingface.co`, `figshare`, `pasteur.epa.gov`,
`trc.nist.gov`, `ilthermo.boulder.nist.gov`, `pmc.ncbi.nlm.nih.gov`). Each
left a list of "one afternoon's download-and-grep" items. These are the ones
closed from Nate's machine, which reaches all of them.

Two verdicts flip. One agent claim was wrong. One major dataset turned up that
none of the four found.

---

## 1. DyeData206 — CLOSED, and it is DEAD

The industrial agent rated this *"the second-best electrochemical find after
E-03"*, conditional on the fluorinated count, reasoning that cationic dyes
often carry CF₃ and PF₆⁻/BF₄⁻. Its threshold was ">40 fluorinated".

Downloaded from figshare (`10.6084/m9.figshare.25852909`, **CC BY 4.0**,
`DyeData206.csv` 48.3 kB + `DyeData58.csv` 12.9 kB).

- **207 rows, 171 unique dye structures, 36 distinct DOIs.**
- **10 fluorinated dyes.** Distribution: 1 F (6), 2 F (1), 3 F (1), 6 F (2).
- Of those 10, **9 have a reduction potential and 3 an oxidation potential**.

**Verdict: DEAD.** Ten compounds, well below the threshold the agent itself
set.

One thing worth recording. I checked the counter-ion trap explicitly — PF₆⁻
and BF₄⁻ are supporting electrolyte, not part of the dye, so fluorine in the
salt must not be counted as fluorine in the molecule. **The difference was
zero rows**: the SMILES in this file do not carry the electrolyte. So the
agent's concern was well founded and the file happens to be clean.

**Adopt its provenance schema though.** It carries per-row quality grades
assigned by named human validators — reduction: 47 HQ / 15 MQ / 36 LQ;
oxidation: 33 HQ / 32 MQ / 28 LQ — plus separate columns for the solvent,
electrolyte and reference electrode of each measurement, and a flag for
whether the value is a half-wave or a peak. That is the best provenance design
seen in any redox source, and worth copying.

---

## 2. OpenPoly — CLOSED, and it is the largest experimental fluorinated polymer set found

Downloaded from `huggingface.co/datasets/cooperzvegintzov/OpenPoly`
(`experiment_polymer_data.xlsx`, 1.63 MB, **CC BY 4.0**).

**13,116 rows · 12,804 unique PSMILES · 1,569 unique fluorinated structures ·
39 numeric properties · a per-row `Reference` column.**

Fluorinated coverage, which is what all four agents wanted and none could get:

| property | total | **fluorinated** | range |
|---|---|---|---|
| **Tg (K)** | 8,471 | **1,128** | 130 – 975 |
| **O₂ permeability (Barrer)** | 757 | **205** | 2.8e−4 – 1.87e4 |
| **N₂ permeability** | 678 | **199** | 1.6e−4 – 1.66e4 |
| **CO₂ permeability** | 706 | **196** | 1.8e−3 – 4.7e4 |
| **CH₄ permeability** | 568 | **183** | 4.1e−4 – 3.5e4 |
| **H₂ permeability** | 519 | **134** | 2.3e−2 – 3.68e4 |
| **He permeability** | 408 | **96** | 5.5e−2 – 1.78e4 |
| Bandgap, chain (eV) | 3,380 | 241 | 0.02 – 9.86 |
| Bandgap, bulk (eV) | 561 | 75 | 0.39 – 10.1 |
| **Refractive index** | 532 | **61** | 1.25 – 2.94 |
| Atomization energy (eV) | 390 | 54 | |
| **Ionization energy (eV)** | 370 | **51** | 3.56 – 9.84 |
| **Electron affinity (eV)** | 368 | **51** | 0.39 – 5.18 |
| Crystallization tendency (%) | 432 | 21 | |
| **Td (K)** | 175 | **7** | 435 – 902 |
| Tm (K) | 170 | 7 | 289 – 627 |
| Dielectric constant, total | 295 | 6 | 2.61 – 7.69 |
| Ion exchange capacity (meq/g) | 72 | 5 | |
| Methanol permeability (cm²/s) | 30 | 2 | |
| Water contact angle (°) | 177 | 7 | 0 – 138 |

### 2a. Td: the agent's top conditional PURSUE is DEAD — **7 fluorinated**

The industrial agent called thermal decomposition onset *"the second-best BDE
argument in my domain after k(OH)"* and said **"PURSUE the moment someone
counts the fluorinated repeat units in OpenPoly's Td column."**

Counted: **7.** Of 175 total.

**Verdict: DEAD.** The mechanism argument was sound — decomposition onset is
initiated by homolysis of the weakest bond, which is exactly what the BDE
model predicts — and the data is not there. This now joins thermal destruction
(2 compounds) and deiodinase inhibition (3–17) in the same category:
**BDE and the redox models keep landing on mechanistically perfect endpoints
with no data.** That is a pattern, not three coincidences.

### 2b. Gas permeability: REVIVED — ~200 fluorinated polymers across six gases

This overturns my own earlier verdict. I closed the polymer gas-permeability
route in Round 15 because the Bath deposit held **7** fluorinated polymers of
204. OpenPoly holds **96 to 205 fluorinated polymers per gas**, experimental,
CC BY 4.0, with a per-row reference.

Why it matters mechanistically: permeability P = D × S, and **S, the solubility
coefficient, is a gas-to-condensed-phase partition coefficient** — the same
class of quantity as logKaw. I retracted that hook earlier on the grounds that
the fluorinated species in gas-separation data is the *polymer* rather than
the penetrant, which is still true. But with six gases as the varying partner
and ~200 fluorinated polymers as the varying medium, the polymer-side
featurisation is exactly what his models are for, and this is now a real
target rather than a 7-compound curiosity.

Six gases also means a **multi-task** setup, and the permeability spans seven
to eight orders of magnitude.

**Verdict: PURSUE.** Highest-value item in this closure round.

### 2c. Ionization energy and electron affinity: 51 fluorinated each, **experimental**

Worth flagging hard. Nineteen rounds and two agents established that the
oxidation- and reduction-potential models have essentially no experimental
fluorinated endpoint — the only candidate being 45 perfluoroalkyl halides
(~60% fluorinated, electrode-dependent, no SMILES).

OpenPoly carries **51 fluorinated polymers with experimental ionization energy
and 51 with experimental electron affinity**. IP is the gas-phase analogue of
an oxidation potential; EA of a reduction potential. These are polymers, not
small molecules, and IP/EA are not solution-phase redox potentials — so the
link is INDIRECT, not DIRECT. But it is **experimental, fluorinated, open, and
51 of each**, which is more than anything else on offer for those two models.

**Verdict: PURSUE-IF** — second-best home for the redox models, behind the
halide set and ahead of everything else.

### 2d. Two agent claims corrected

- The industrial agent recorded **methanol permeability** as *"no dataset
  found in any form"*. It is in OpenPoly — 30 rows, 2 fluorinated. The claim
  was wrong; the practical conclusion (too small) survives.
- It also recorded **ion exchange capacity** as needing no model because it is
  stoichiometric arithmetic. I agree with the reasoning, and note the data
  exists anyway: 72 rows, 5 fluorinated.

---

## 3. ILThermo — RESOLVED, and the agent was right to refuse to settle it

The industrial agent explicitly instructed: *"ILThermo remains UNRESOLVED, not
settled. Do not record it as settled either way."* Good discipline. Resolved
now.

The search API returns JSON directly:
`ilthermo.boulder.nist.gov/ILT2/ilsearch?...&prp=` with header
`["setid","ref","prp","phases","cmp1","cmp2","cmp3","np","nm1","nm2","nm3"]`.

- **7,965 viscosity datasets** returned on a single query.
- **Provenance is per-dataset**: every row carries a `ref` field naming the
  source (e.g. "Safarov et al. (2018b)", "Sequeira et al. (2020)").
- `np` gives the number of data points per set, so the record-versus-compound
  distinction is explicit rather than hidden.
- The compounds returned are heavily fluorinated-anion ionic liquids —
  1-octyl-3-methylimidazolium **hexafluorophosphate**,
  1-butyl-3-methylimidazolium **tris(pentafluoroethyl)trifluorophosphate**,
  1-ethyl-3-methylimidazolium **trifluoromethanesulfonate**.

**Verdict: PURSUE-IF.** Provenance is tagged at dataset level and the API is
queryable without a browser, which removes the agent's blocker. The open
question it raised — whether *estimated* values are flagged per row — needs
one record fetch to settle, and `np` plus `ref` suggest the schema supports it.
The fluorinated-anion density looks high, which is what makes it worth the
next hour.

---

## 4. The logKaw circularity question — RESOLVED IN OUR FAVOUR

The fate agent went to Sander's paper Section 3.1 and read the `htype` code
definitions rather than inferring them:

- **M** = original measurements
- **V** = *"the vapor pressure of the pure substance was divided by its
  aqueous solubility"*
- Q = QSPR or similar theory · E = estimate · T = thermodynamic calculation ·
  R = recalculation · L = literature review · C = uncollectable citation ·
  X = secondary source · ? = method unstated · W = probably wrong, omitted

**Because V is a separate code, the M-only subset — 114 fluorinated species,
232 values, 75 references — contains no vapour-pressure-over-solubility
entries.** So a logKaw model trained on M-only is **not** circular with
OPERA's vapour pressure (234 fluorinated) or water solubility (330
fluorinated) sets. The worry was legitimate and the extraction already avoided
it.

Three caveats the agent attached, all worth keeping:

1. If any logKaw training used the **full 486-species fluorinated set**, that
   contains V and Q entries and a "win" on OPERA VP or WS *would* be partly
   circular. **State which subset trained the model.**
2. Over half the fluorinated values are `htype=Q`, so a naive user of this
   compilation trains on QSPR output.
3. Codes **R, X and C are not independent observations**. The 75-reference
   count for the M subset is the correct denominator; any larger count is
   inflated.

**And a tautology to avoid:** K_oa ≈ K_ow/K_aw. Any octanol–air model built
from his logKow and logKaw models is a tautology, not a prediction, and must
not be validated against measured K_oa and reported as independent. OPERA's
KOA set has **1** fluorinated compound anyway.

---

## 5. TFA formation yield — the fate agent's pushback, which I accept

A compiled dataset exists and is open: *Environ. Sci.: Atmos.* 2026,
`10.1039/d5ea00179j`, **CC BY 3.0**, Table 2 covering **47 compounds** (30 if
restricted to HFCs, HFOs, HCFCs and halons), for TFA, PFPrA and PFBA, drawing
on ~13 yield-related references.

The agent recommends **not** building an ML model, and the reasoning holds:

- The yields are **not chamber measurements.** They are derived from
  literature rate coefficients, quantum yields, TUV photolysis calculations
  and semi-empirical estimates with assumed deposition lifetimes and hydration
  efficiencies. Many entries are upper limits ("<58"); some are ranges
  ("54–60") or ±values.
- It is a **branching ratio**, not a scalar property — physically privileged
  near 0, ~0.5 and ~1, with only ~30–47 parents in existence.
- The determinant is a **mechanistic graph property** — whether oxidation
  leaves a CF₃–C(O)– moiety — far better captured by a SMARTS rule over a
  predicted degradation pathway than by a regressor on fingerprints.
- **None of the seven models applies.** Yield is not a rate.

And the finding that matters most: **the headline TFA yields circulating in
the EU regulatory debate are computed or derived, presented in the same table
column as the handful of measured ones, largely untagged per row.** That is
the same silent-mixing problem caught in Sander's compilation, sitting in a
live policy dataset. The incumbent is *an assumed constant* — a 0.95
ozonolysis yield applied to all HFOs — which is the weakest incumbent anywhere
in this project.

**Verdict: PURSUE-IF, as a curated open dataset plus a mechanistic rule set,
explicitly not as one of the seven models.** If the platform's value
proposition is strictly "the seven models", this is out of scope. If it is
"screening PFAS replacements", it is among the highest-leverage items found.

---

## Still open after this round

| item | blocker | who can close it |
|---|---|---|
| **ThermoML fluorine sweep** (viscosity, dielectric constant, Tb, density; per-datum method *and* uncertainty — the best provenance anywhere) | 1.2 GB archive at `data.nist.gov/od/ds/mds2-2422/`; ThermoPyL is MIT on GitHub | Nate's machine, ~30 min |
| **NRL foam SI XLSX** fluorinated count (`ao5c01726_si_002.xlsx`, 471 kB) | PMC/ACS refuse automated fetch | browser session |
| **NIST SRD 17 k(OH)** — >38,000 reaction records, >12,000 papers, per-record method and uncertainty; coverage stops ~2000 so most HFOs absent | no bulk download offered | needs scraping or a data request |
| **J-STAGE file manifest** for the 45 perfluoroalkyl halides | record page renders no file list to automated fetch | browser session |
| **EPA ScienceHub file** the regulatory agent rated its single most important find | `pasteur.epa.gov` refused that agent; **it worked from Nate's machine earlier** | Nate's machine |
| **OROP fluorinated count** (193 experimental redox potentials) | not located | one search |
| **ASHRAE 34 / ISO 817** consolidated LFL + heat of combustion + burning velocity table | no open consolidated edition found | may not exist openly |
