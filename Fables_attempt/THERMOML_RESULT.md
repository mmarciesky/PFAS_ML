# ThermoML, swept — the largest find in the project

Run 2026-11-25 on `27_thermoml_sweep.py` over the extracted archive. Archive
SHA-256 verified against the NIST record before extraction:
`231161b5e443dc1ae0e5da8429d86a88474cb722016e5b790817bb31c58d7ec2`.

Three agent sessions were blocked from every NIST host and could not open this.
It was downloaded here in three seconds.

---

## Totals

| | |
|---|---|
| XML files parsed | **11,921** (2 unparseable of 11,923) |
| Distinct articles | **11,921** |
| Distinct compounds | **8,517** |
| **Fluorine-containing compounds** | **1,120 — 13.2 %** |
| Journals | J. Chem. Eng. Data 5,421 · J. Chem. Thermodyn. 3,248 · Fluid Phase Equilib. 2,145 · Thermochim. Acta 910 · Int. J. Thermophys. 197 |
| Years | 2003–2019 |
| Licence | NIST open |

**Every data point carries its article's citation.** That is the column the
provenance audit found nothing else in this project has — of 133 tables in the
`chemicals` package exactly two carry a reference column, `BP_QR.sdf` has none
at all, and the OPERA 2.9 updates attribute to web scrapers rather than
literature.

Per-compound output with its property list and article DOIs is at
`reports/27_thermoml_compounds.csv` (3.1 MB).

---

## Fluorinated coverage by property

| property | blocks | **fluorinated compounds** |
|---|---|---|
| Mass density, kg/m³ | 23,070 | **588** |
| Viscosity, Pa·s | 8,475 | **344** |
| Triple point temperature, K | 1,957 | **264** |
| Vapour or sublimation pressure, kPa | 8,067 | **255** |
| Normal melting temperature, K | 2,747 | **241** |
| **Surface tension, liquid–gas, N/m** | 2,525 | **216** |
| Molar enthalpy of transition or fusion, kJ/mol | 2,876 | **190** |
| Electrical conductivity, S/m | 1,162 | **168** |
| Molar heat capacity at constant pressure | 3,113 | **156** |
| Refractive index (Na D-line) | 6,772 | **138** |
| Activity coefficient | 9,696 | 115 |
| Speed of sound, m/s | 5,781 | 111 |
| Liquid–liquid equilibrium temperature, K | 892 | 97 |
| Solid–liquid equilibrium temperature, K | 2,751 | 91 |
| Molar enthalpy of vaporisation or sublimation | 903 | 61 |
| Molar volume, m³/mol | 282 | 59 |
| Binary diffusion coefficient, m²/s | 540 | 54 |
| Critical temperature, K | 694 | 46 |
| Thermal conductivity, W/m/K | 484 | 44 |
| Kinematic viscosity, m²/s | 283 | 43 |
| Critical pressure, kPa | 606 | 41 |
| **Henry's Law constant (mole fraction scale), kPa** | 549 | **28** |
| Relative permittivity at zero frequency | 264 | 21 |
| Azeotropic composition, mole fraction | 247 | 18 |

---

## What this displaces

**Surface tension is the headline.** The project's surfactant surface-tension
asset was SurfPro's **18** fluorinated values, of which only 12 survive a
modelling-DOI filter. The five `chemicals` pure-liquid compilations union to
**55**. ThermoML has **216 fluorinated compounds with liquid–gas surface
tension, each with a citation.** That is twelve times SurfPro and four times the
`chemicals` union, and it is the endpoint the chrome-plating regulation
legislates.

It is liquid surface tension rather than surfactant γ at the CMC, so it does not
replace SurfPro — but it is the right base for the fine-tuning design, and it
reaches the low-fluorine end that SurfPro structurally cannot, SurfPro having a
minimum nF of 4 with not one mono-, di- or trifluorinated surfactant.

**Triple point: 264 against Staveley's 41.** Six times, with provenance.

**Vapour pressure: 255 with per-point citations**, against OPERA's 567 across
371 citations — fewer compounds, better provenance, and an independent source
for cross-checking the 390 DIPPR-derived rows that are OPERA's live IP question.

**Melting point 241, density 588, viscosity 344, refractive index 138, heat
capacity 156.** Density and viscosity had no fluorinated-counted source in this
project at all.

**And the Henry's Law constant gives 28 compounds on a mole-fraction scale** —
small against Sander's 114 measured species, but independent of it, which is
what a validation set needs to be.

---

## One item it may already answer

The repository hunter argued that O₂ and CO₂ solubility in perfluorocarbons is
not a missing deposit, because the IUPAC-NIST Solubility Data Series volumes for
oxygen and carbon dioxide in non-aqueous solvents were digitised into ThermoML.
The property vocabulary here supports that: **mole fraction appears on 16,728
blocks with 360 fluorinated compounds**, and Henry's Law constant on 549 with
28 — and gas solubility in ThermoML is recorded as composition at phase
equilibrium rather than under a "solubility" property name.

So the next query is a filter on the existing sweep output for binary systems
pairing O₂ or CO₂ with a perfluoroalkane, not another download.

---

## Caveats

The compound-level fluorine test reads `sFormulaMolec` with element-symbol
tokenising, so Fe, Fr, Fl and Fm cannot false-positive. Compounds are
deduplicated on StandardInChIKey across all 11,921 files, so **1,120 is a
compound count, not a record count** — the block counts in the table are the
record-side figure and the two must not be conflated.

Property attribution is per data block: a property is credited to the compounds
of its own `PureOrMixtureData` block. For mixture blocks that means a compound
is credited with a property measured on a solution containing it, which is
correct for density and viscosity and needs care for the equilibrium and excess
properties.

Two files of 11,923 failed to parse and are unaccounted for.
