# Round 2 — the crystallinity descriptor hunt. Premise refuted.

Agent report, 2026-11-25. **This round's headline pop is that the question was wrong**,
and the refutation is better evidenced than the claim it replaces.

---

## VERDICT

**Crystallisability is molecular. Degree of crystallinity is not.**

With a sharpening that changes what to do next: the molecular proxies that genuinely are
repeat-unit properties — **T_m and observed ΔH_fus** — are the one place bulk experimental
data actually exists, and it is **licence-blocked rather than non-existent.** That is a
procurement problem, not a physics problem, and a different problem from the one the
branch was sent to solve.

---

## Q1. Does structure-keyed crystallinity data exist? No.

**The largest curated crystallinity collection in the literature is 107 polymers and it
contains zero fluoropolymers.**

Venkatram, Kim, Chandrasekaran & Ramprasad, *J. Phys. Chem. B* 2020 — the only
purpose-built crystallinity dataset:

- **107 high-fidelity polymers** (XRD or NMR, or derived from heat of fusion and density),
  curated from Mark's handbook, CROW's Polymer Database and PoLyInfo; **plus 429
  low-fidelity** = DSC heats of fusion ratioed against **Van Krevelen group-contribution
  estimates of ΔH_fus(100% crystalline)**.
- Label as published: `% crystallinity = 100 × ΔH_fus,observed / ΔH_fus,100% crystalline`.
  **Where a polymer has several reported values they take the median** and rename the
  target **"tendency to crystallize."**
- **Method is pooled, not a column** — XRD, NMR, IR, heat-of-fusion and density values sit
  in one target vector. Mitigated by medianing, not by recording method.
- **Fluoropolymers: none.** nF>0 = **0 of 107** and **0 of 429**. PVDF appears only in a
  reference title.
- Neither data nor code released; served through polymergenome.org. No licence stated.
- Three numbers: 536 records / 536 compounds / handbooks + PoLyInfo, not enumerated.

**polyVERSE, VERIFIED by enumerating the git-tracked file list:** 20 property folders
under `Other/`. **No crystallinity, no T_m, no ΔH_fus, no tribology.** The single
occurrence of "crystallin" in the whole repo is the phrase "Liquid Crystalline" inside a
reference title in `melt_viscosity_dataset.csv` line 305.

**`Other/bandgap_crystal/bandgap_crystal.csv` is a "polymer crystal" dataset with no
crystal in it** — 236 rows × 3 columns (`SN, smiles, bandgap_crystal`), no unit cell, no
space group, no coordinates. nF>0 = **35**, and **28 of those exceed 0.3 F per heavy
atom** (max 0.64, median repeat unit 12 heavy atoms) — so unlike the 98-heavy-atom trap,
this set's fluorinated half is genuinely PTFE-class fluorine density.

**All large open polymer-MD corpora are structurally incapable of emitting a
crystallinity.** OMersBench (64 MB) inputs are `anneal_temp`, `input_tacticity: atactic`,
`forcefield: GAFF2_mod`, `n_chains`, `copolymer_ratio`; ADEPT's pipeline directory is
literally `1.AmorphousGeneration`; RadonPy likewise. **They build amorphous cells.**

**PolymerBenchmark2026's `DATA_PROVENANCE.md` line 183ff:** "PoLyInfo is not included in
the public source inventory and must not be [redistributed]… restricted data is absent
from the Git index and release archive." Independent corroboration that the only large
experimental source is licence-blocked.

---

## Q2. Is crystallinity a property of a structure? No — and the field's own schema says so.

**This is the cleanest finding in the branch.**

**PoLyInfo files crystallinity under "Crystallographic information" as a sample-level
item, alongside orientation, crystal type and crystal structural information — in the
same block as processing information — and the help page notes these do NOT appear in the
Property item list.** By contrast T_m and heat of fusion *are* counted properties, with
27,718 / 44,059 and 9,527 / 17,794 points respectively.

**The schema of the largest experimental polymer database draws exactly the line this
branch was asked about, and draws it against degree of crystallinity.**

The one published crystallinity model concedes the same point in its construction: it
cannot take *the* crystallinity of a polymer, so it takes the **median of all reported
values** and renames the target **"tendency to crystallize."** That is a crystallisability
label wearing a percentage's units.

### Sorting the candidate quantities

| Quantity | Molecular or process? | Public structure-keyed data |
|---|---|---|
| Equilibrium melting temperature T_m° | **Molecular** (measured T_m is depressed by lamellar thickness, so published T_m is weakly process-contaminated) | **Yes** — PoLyInfo 27,718/44,059; Polymer Genome 2,079–2,084 points, GPR RMSE_CV 27.1 K |
| ΔH_m° of the perfect crystal | **Molecular** | **Partly** — PoLyInfo 9,527/17,794, but these are *observed* ΔH_fus of real specimens, i.e. ΔH_m° × X_c; the perfect-crystal reference is reached by Van Krevelen group contribution, itself a structure→property model |
| Unit cell + chain conformation | **Molecular** | **Essentially none** — see Q4 |
| Crystallisability | **Molecular** | **Yes, thinly** — the 107/429 set, nF = 0 |
| **Degree of crystallinity X_c (%)** | **Process.** Cooling rate, annealing, orientation, molar mass, nucleating agents | **Not as a property anywhere** |
| Crystallisation kinetics (Avrami n, t½) | Mixed — rate constant is process, intrinsic growth-rate function is molecular | **None.** What exists is MD/order-parameter nucleation analysis (arXiv 2311.00454, 2507.17980) — simulation diagnostics, not structure→property |
| β-phase fraction of PVDF | **Process + polymorph selection** (poling, stretching, quench). Not a repeat-unit property at all | None |

### The decisive arithmetic

A single PTFE grade spans **50–80%** crystallinity, so X_c carries roughly **30
percentage points of pure process variance**. The best structure→X_c model in print has
**RMSE 12.6–17%**. **The model's error bar is smaller than the physical spread of one
material**, which is only possible because the label was medianed into a different
quantity.

---

## Q3. Existing models — one lineage, one group, fluorine-free

**(a) Venkatram et al. 2020 — the incumbent crystallinity model**

- Split: random train/test averaged over 50 runs; 5-fold CV for hyperparameters.
- Metric: RMSE. Co-kriging **12.58%** (407 low-fi) and **13.06%** (429 low-fi);
  single-fidelity GPR **17.04%**. **Polymer Genome's own paper reports 8.38% for the same
  co-kriging model** — a three-way inconsistency across the group's own publications for
  one model.
- **Test size: 22 polymers** (~20% of 107). **Expected fluoropolymers in that test set:
  zero, because the parent set has none.**
- Code and weights **not public**.
- **Descriptors used (Rule 0 deliverable):** a **256-feature hierarchical fingerprint** —
  atom triples, chemical building blocks, RDKit QSPR descriptors, **morphological
  features, and melting temperature** — LASSO-reduced to **14 features for GPR, 97 for
  co-kriging**.
- **Split artefact:** the multifidelity gain is reported against a 429-point low-fidelity
  set whose labels are themselves **group-contribution output** (Van Krevelen ΔH_fus°).
  The "improvement" is partly the model learning a group-contribution scheme it could
  compute directly.

**(b) The model takes measured T_m as an input feature.** This is the inverse evidence and
it is decisive: **the group that owns the only crystallinity model feeds measured melting
temperature in as a descriptor** rather than predicting it jointly, despite having a
2,084-point T_m model on the same platform. Read plainly — the field believes T_m is
worth measuring and believes crystallinity is not predictable from structure alone.

**(c) Polymer Genome / MTL / polyGNN — carried as two tasks, forever ~300 points**

- Polymer Genome (*J. Appl. Phys.* 2020, Table I row 22): "Tendency to crystallize,"
  co-kriging, 429 low-fi + 107 high-fi, error 8.38%.
- MTL (arXiv 2010.15166, Table 1): **X_c "crystallization tendency (DFT)" 432 points,
  range 0.1–98.8%**; **X_e "crystallization tendency (exp.)" 111 points, range 1–98.5%** —
  kept as two tasks precisely because they cannot be merged. No measurement method
  recorded, no DFT method stated. Fingerprint 953 components.
- polyGNN (*Chem. Mater.* 2023): both X_c and X_e among 34 properties, both starred as
  **≤300 points**. RMSE **13.1 ± 4.6** (PG-MLP) and **15.0 ± 3.7** (polyGNN), random 4:1
  split repeated 3×. **Test set ≈ 60–85 polymers, expected fluoropolymer count zero.**
- **Rule 1 provenance conflict:** the MTL table labels its 432-point X_c as **DFT**,
  whereas Venkatram's 429-point low-fidelity set is **DSC heat-of-fusion ÷ Van Krevelen
  group contribution**. 432 vs 429, same group, same era, same property. **One of the two
  provenance labels is wrong and it could not be resolved. Treat any "DFT crystallinity"
  column from this lineage as suspect.**

**(d) polyOne (100M hypothetical polymers × 29–36 properties)** carries crystallization
tendency as a channel, but **every value is polyGNN prediction output** — a ≤300-point,
zero-fluoropolymer model extrapolated 100 million times. **This is a model-output file,
not data**; using its X_c column as a descriptor source would be the refractive-index trap
at 10⁵ scale.

**(e) No model exists for:** ΔH_m° of the perfect crystal from structure (the only route
in use is Van Krevelen group contribution, a 1990 hand-built scheme); Avrami parameters
from structure; unit cell from repeat unit for semicrystalline thermoplastics; β-phase
fraction of PVDF from composition.

---

## Q4. The crystallographic route — real physics, no bulk data

**A unit cell is a property of a structure in a way a percentage is not. But
structure-keyed polymer crystallographic data does not exist in bulk.** The most
disappointing answer in the branch, because the physics was on our side.

- **Cambridge Structural Database:** the CCDC's own polymer guidance covers **coordination
  polymers and extended structures** at length and organic polymers only in passing (an
  `ORGANIC POLYMER` class flag). CSD is a **single-crystal** archive; polymer chain
  crystals are solved from **fibre patterns**, which are not CSD deposits.
- **Huan et al., *Sci. Data* 3, 160012 (2016)** — the nearest thing to bulk: **1,073
  entries** = 34 common polymers rebuilt from published data + 786 generated (314 organic,
  472 organometallic) packed by **USPEX / minima-hopping crystal structure prediction** +
  253 molecular crystals from the Crystallography Open Database at ≤~1,500 Å³, all relaxed
  in VASP. **Released as CIFs `0001.cif`–`1073.cif` with optimised cells**; properties are
  atomization energy, bandgap, dielectric constant — **electronic, not thermal.** Mostly
  hypothetical and organometallic. Fluorine presence UNCERTAIN.
- **PoLyInfo** holds "crystal type" and "crystal structural information" per sample — the
  only large experimental store — registration-gated, no bulk download, no redistribution.
- **Fibre-diffraction cells for the fluoropolymers that matter exist as individual papers,
  not a database.** PTFE's 13/6 → 15/7 helix transition at 19 °C is a single-paper
  quantity per polymer. arXiv 1309.6943 (EPSR of semicrystalline PTFE and PCTFE) is the
  worked example of the effort: two polymers, one study. **There is no deposit to harvest.**

---

## Q5. Polymer tribology keyed to structure — and the reason is worse than thinness

**The published models do not use chemical structure at all, and they do not use
crystallinity either.**

**VERIFIED — Yan et al., *Polymers* 2024, 16(3), 356, CC BY 4.0, data in SI S1/S2:** a
single fixed composition — **PTFE 65% / polyimide 5% / mica 30%**, ~75 µm PTFE powder.
Test matrix 4 speeds (10/15/20/25 m s⁻¹) × 5 temperatures (RT/50/90/120/150 °C) × 2 loads
(0.05, 0.10 MPa) = **40 condition combinations**; counterface 16Cr3NiWMoVNbE (HRC ≥ 50),
Mobil Jet Oil II, 10 min per test, 2–3 repeats. Targets COF and **wear rate in mm³/(N·m)**.

**Input features: temperature, load, speed — nothing else. No SMILES, no filler variation,
no crystallinity.** RFR / GBR / XGBoost, random 7:3 split, RMSE and R² in a figure only.

**Rule 4: 40 records, 1 material, 1 reference.** Rule 6: no machine-readable structure.
Rule 5: PFAS-ROUTE only, no PFAS-free comparator anywhere in the file.

Two further PTFE-composite wear ML papers exist (glass-filled PTFE PMC11435934;
Taguchi-Deng + SVR PMC9213422), CAPTCHA-walled, REPORTED as the same shape.

**The route-conditioning is total — not merely that the test matrix dominates the
material, but that the material is a *constant* in these studies. Every published polymer
tribology ML model is an interpolator over one formulation's test matrix.**

---

## Which endpoints this revives

**Blunt answer: zero of the dozen revive on crystallinity data. The claim that a dozen
endpoints come back at once does not survive contact with the sources.**

- **Revived by the molecular proxies, if PoLyInfo access is bought: side-chain
  crystallinity in fluoroalkyl acrylate textile finishes.** The side-chain melting
  transition is a DSC quantity of the repeat unit, and **the C8→C6 cliff is a cliff in
  T_m.** A side-chain-T_m model plus a crystallisability gate reproduces the rank order of
  the cliff without ever needing an X_c percentage. **The single best-supported revival
  and the only endpoint where this hunt pays.**
- **Revived as a gate only, not a magnitude: PVDF piezoelectric d₃₃.** Crystallisability
  answers "can this chemistry crystallise at all," correctly sending amorphous candidates
  to zero. It cannot deliver d₃₃, because β-phase fraction is set by poling and
  stretching. **Screening-useful as a hard filter, useless as a predictor.**
- **Not revived, and crystallinity was never the binding descriptor: PTFE friction and
  specific wear rate** (all five use categories). The published tribology models use load,
  speed, temperature and filler on a fixed formulation. What gates these endpoints is a
  **structure-keyed tribology dataset that does not exist**, plus the transfer film's
  dependence on counterface and PV. **Supplying X_c would not move them.**
- **Not revived, wrong descriptor named:** melt elasticity and fibrillation need M_w,
  M_w/M_n and entanglement density; compressive creep at 10⁷ s needs free volume and
  entanglement density (PG fractional free volume is 128–133 experimental points);
  birefringence needs chain orientation, which is — like crystallinity — a PoLyInfo
  *sample* attribute; abrasion durability and laminate water uptake are composite and
  route-conditioned with no structure-keyed target data.

---

## Minimum acquisition programme

Deliberately small. The point is not to build a crystallinity model; it is to **anchor the
molecular proxies on fluorine chemistry, where every existing model has zero training
examples.**

**Panel, 14–18 specimens:** PTFE (3 grades, low/medium/high molar mass, to span the 50–80%
range deliberately) · FEP · PFA · PVDF (2: as-received and β-poled, to make the process
axis explicit) · ETFE · PCTFE · plus the **fluoroalkyl acrylate side-chain series as the
core — C8, C6, C4 side chains, 3–4 compositions** — which is where the chemistry actually
decides.

**On every specimen, same specimen, thermal history recorded:**
1. **DSC** — first and second heat at a fixed 10 K min⁻¹ plus one controlled-cooling run:
   observed ΔH_fus, T_m, and for the acrylates the side-chain melting transition. Report
   X_c against a *stated* ΔH_m° reference, never a silent one.
2. **WAXD** — peak-deconvolution X_c on the same specimen, so the DSC↔XRD disagreement is
   **measured rather than assumed. This single pairing is the method column the whole
   literature lacks.**
3. **Density** — gradient column or pycnometry, the third method on the same specimen.
4. **One annealing arm** on PTFE and PVDF only, two cooling rates: turns "crystallinity is
   process-dependent" from an argument into a number in our own hands.

**Scale: ~16 specimens × 3 methods + 4 annealing arms ≈ 52 measurements.** A few weeks of
instrument time, yielding what no published set has — **fluoropolymer crystallinity with
per-row method provenance and recorded thermal history**, which is simultaneously the
calibration needed to use any PoLyInfo ΔH_fus value honestly.

---

## Contradictions of the brief — i.e. of our own prior findings

1. **"Zero fluorine-containing compositions" in `AM_hardness/combined_dft_exp.csv` is
   WRONG.** It contains **419 unique fluorine-containing compositions across 2,195 rows** —
   AgF, Ag₂F, AlF₃, Na₃AlF₆ (cryolite), K₂AlF₅, Li₁₈Al₆F₃₆ — confirmed by element-regex
   parse, not substring match. Inorganic fluorides, still useless for polymer tribology,
   so the file's verdict is unchanged. **But a downstream agent told "zero fluorine" could
   wrongly conclude the project holds no fluorine-bearing hardness data at all.** The row
   arithmetic (five categories of exactly 10,798 plus 2,830 experimental) is confirmed.
2. **"Roughly a dozen endpoints come back to life at once" is not supportable.** One
   revives, one gains a gate, the tribology endpoints are blocked by a missing *tribology*
   dataset rather than a missing crystallinity descriptor. **The leverage estimate rested
   on a mechanism argument the incumbent models do not share.**
3. **"The single descriptor whose absence kills the most endpoints" overstates the
   unification.** The eight families need at least **four distinct missing things**: a
   molecular melting/crystallisability descriptor (acrylates), a polymorph/process
   variable (PVDF β), a molar-mass/entanglement descriptor (melt elasticity, creep), and a
   route-conditioned test-matrix dataset (all tribology, abrasion, laminates). **Two prior
   agents converging on one descriptor looks like convergence on the most mechanistically
   satisfying answer rather than the binding constraint.**
4. **"Degree of crystallinity together with lamellar crystal habit / morphology" is two
   different things with different fates.** Crystallinity at least has a 107-point dataset
   and a published model. **Lamellar habit and morphology have nothing at all** — no
   dataset, no model, no descriptor, in any source reached. Treating them as one descriptor
   hid that the morphology half is strictly worse off.
5. **A positive:** the `[*]`-normaliser trap did not bite anywhere counted — 0 of 236
   unparseable in `bandgap_crystal.csv` using plain RDKit on raw PSMILES.

---

## Unreachable — exact URLs, for fetching from Nate's machine

- `https://khazana.gatech.edu/dataset/` — **ROBOTS_UNREACHABLE.** The only stated open home
  of the Ramprasad DFT/crystal data. **Highest-value single fetch in this branch:** should
  hold the 1,073 polymer-crystal CIFs with cells, and would settle whether fluoropolymers
  are among them.
- `https://doi.org/10.5061/dryad.5ht3n` — Dryad tarball of CIFs `0001.cif`–`1073.cif` for
  Huan et al. Dryad refused throughout this project.
- `https://doi.org/10.17172/NOMAD/2016.01.27-1` — the 4,292 DFT runs behind the same set.
- `https://zenodo.org/records/7766806` and `https://zenodo.org/records/7124188` — polyOne.
  **Fetch only to confirm it is prediction output and check for a provenance flag — not as
  a data source.**
- `https://pmc.ncbi.nlm.nih.gov/articles/PMC10857071` and `.../PMC11435934` — PTFE
  tribology ML papers, CAPTCHA-walled.
- `https://mdpi.com/article/10.3390/polym16030356/s1` — Tables S1/S2, the 40-row
  PTFE/PI/mica COF and wear-rate data, CC BY 4.0. **The only openly licensed polymer
  wear-rate data located**, one formulation notwithstanding.
- `https://polymer.nims.go.jp/` — **PoLyInfo. Registration-gated rather than
  proxy-blocked.** The decision to take to Nate: **T_m 27,718–44,059 points and Heat of
  Fusion 9,527–17,794 points, with per-point measurement method and processing
  conditions**, is the largest single data prize identified anywhere in this branch, and
  its terms forbid redistribution — which is why PolymerBenchmark2026 excludes it.
- Venkatram et al. 2020 SI (the 107/429 tables) is behind ACS, but **the paper PDF is
  reachable** at `https://ramprasad.mse.gatech.edu/wp-content/uploads/2020/07/CrystallinityIndex-JPCC2020.pdf`.
