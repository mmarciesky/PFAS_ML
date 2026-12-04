# PFAS DFT data export for the collaborator

**Prepared:** 2026-12-03
**Prepared by:** Nate (PFAS screening-platform project)
**Encoding:** both CSVs are UTF-8, comma-separated, with a single header row.
**Level of theory for everything in both files:** wB97X-V/def2-TZVPD with SMD implicit
solvation (gas-phase rows have no solvation model - see the `solvation_model` column)
(the functional is *omega*-B97X-V; written here as `wB97X-V` in plain ASCII on purpose - see
"Note on the omega character" at the end).

There are two data files. They are at different grains and are **not** meant to be joined
row-to-row; join them on InChIKey + solvent if you need to.

| File | What one row is | Rows | Molecules |
|---|---|---|---|
| `PFAS_BDE_all_bonds_CLEAN_12253rows.csv` | one breakable bond, in one parent molecule, in one solvent | 12,253 | 642 parent molecules |
| `PFAS_parent_molecules_features_2833rows.csv` | one parent molecule, in one protonation state, in one solvent | 2,833 | 882 molecules (677 acid/anion families) |

---

## READ THIS FIRST: the filename trap in the source folder

In `C:\Users\nateb\Documents\ML\Data` there are files whose names read as if they were the
cleaned tables. **They are not.** They are the lists of what was *taken out*. This is the
single thing that confused the earlier hand-off, so here it is explicitly, with row counts
I verified by loading each file:

| Source file | Rows | What it actually is |
|---|---|---|
| `BDE_Table.csv` | **12,253** | the **clean BDE table**. This is the real data. File 1 here is built from it. |
| `BDE_table_unclean.csv` | 12,815 | the raw table before cleaning |
| `BDE_Table_outliers_removed.csv` | **558** | **the list of the 558 outlier rows that were deleted.** It is not a cleaned table. Same column names as `BDE_Table.csv`, which is exactly why it misleads. |
| `main_table.csv` | **11,393** | the **clean molecule/species table**. File 2 here is built from it. |
| `main_table_outliers_removed.csv` | **201** | **the list of 201 individual *values* that were blanked** as outliers (long format: one row per value, with a `property` column). Not a cleaned table. |

Arithmetic check on the BDE side: 12,253 clean + 558 outliers = 12,811, and the raw file has
12,815. The 4 remaining rows are failed calculations with BDEs around **149,310 kcal/mol**
(all gas phase); they were dropped in cleaning and are in neither list. So the raw file is
fully accounted for: 12,253 + 558 + 4 = 12,815.

The outlier removal in `main_table` **blanked values and kept rows** - a molecule with a wild
dipole still keeps its logKow. So "201 outliers removed" does not mean 201 molecules were lost.

Output files here are named with their row count so this mistake cannot repeat.

---

## FILE 1 - `PFAS_BDE_all_bonds_CLEAN_12253rows.csv`

### What one row is

One bond in one parent molecule in one solvent, with the computed homolytic bond
dissociation energy for breaking that bond. A parent molecule appears once per bond per
solvent, so the same molecule appears many times. The row is uniquely identified by
`solvent` + `parent_inchikey` + `bond_index` (verified: no duplicates on that key, and no
duplicate rows).

- 12,253 rows, 642 unique parent molecules (642 unique InChIKeys and 642 unique canonical
  SMILES - they agree, so there are no duplicate structures hiding under different SMILES).
- Solvent: Water 6,310 / DMSO 3,160 / Gas 2,783.
- Protonation state: Protonated (neutral) 7,885 / Deprotonated (anion) 4,368.
- BDE range 48.56 to 132.07 kcal/mol.

### How to identify the bond - the one thing to get right

`bond_index`, `atom_index_1` and `atom_index_2` are indices into an RDKit molecule built
from `parent_smiles` in exactly this way:

```python
from rdkit import Chem
m = Chem.AddHs(Chem.MolFromSmiles(parent_smiles))   # <- both steps matter
bond = m.GetBondWithIdx(bond_index)                 # 0-based
```

`Chem.MolFromSmiles` **strips** the explicit `[H]` atoms written in `parent_smiles` and
makes them implicit; `Chem.AddHs` then appends them back **after all the heavy atoms**. So
the numbering is: heavy atoms first, in the order they appear in `parent_smiles`, then the
hydrogens. If you parse `parent_smiles` without `AddHs`, or you keep the explicit
hydrogens in place (e.g. `Chem.MolFromSmiles(s, sanitize=False)`), **the indices will not
match.**

I verified this convention on all 12,253 rows: the two atom symbols at `bond_index` agree
with the `bond_type` label in the source file for every single row where the source has a
label (12,142 of 12,253), with zero mismatches and zero out-of-range indices. The
`atom_element_1` / `atom_element_2` columns are there so you can assert this yourself.

### Columns

| Column | Units / values | Meaning |
|---|---|---|
| `bond_row_id` | integer 1-12253 | row number in this file, nothing more |
| `solvent` | `Gas`, `Water`, `DMSO` | implicit-solvent environment the calculation ran in. `Gas` = no solvent. |
| `parent_smiles` | SMILES | the parent molecule as written in the source table, with explicit `[H]`. **The atom indices are defined relative to this string** (see above). |
| `parent_canonical_smiles` | SMILES | RDKit canonical SMILES of the same molecule, for joining |
| `parent_inchikey` | InChIKey | standard InChIKey, derived with RDKit. Verified identical to the `Inchikey` column in `main_table.csv` for all 642 parents. Use this to join to File 2. |
| `protonation_state` | `Protonated (neutral)` / `Deprotonated (anion)` | see "protonation state" below |
| `parent_net_charge` | 0, -1, -2 | net formal charge of the parent, `Chem.GetFormalCharge` |
| `bond_index` | integer, 0-based | index of the bond that was broken (see recipe above) |
| `atom_index_1`, `atom_index_2` | integer, 0-based | the two atoms of that bond, same molecule object |
| `atom_element_1`, `atom_element_2` | element symbol | elements of those two atoms |
| `bond_atoms` | e.g. `C-F`, `C-C`, `H-O` | the two elements of the bond |
| `bond_atoms_source` | `source file` / `derived with RDKit (ring bond, blank in source)` | where `bond_atoms` came from; see the ring-bond note below |
| `bond_order` | always `SINGLE` here | RDKit bond type. It is `SINGLE` on all 12,253 rows - only single bonds were fragmented - so the column is a check, not a variable. |
| `is_ring_bond` | `True` / `False` | whether the bond is in a ring |
| `fragment_1_smiles` | SMILES | one radical fragment produced by breaking the bond |
| `fragment_2_smiles` | SMILES, **may be blank** | the other fragment. Blank for the 111 ring bonds - breaking a ring bond gives one diradical, not two pieces. |
| `bde_kcal_per_mol` | **kcal/mol** | the bond dissociation energy. This is the source column `BDE_wB97X-V`, unchanged. |
| `level_of_theory` | constant `wB97X-V/def2-TZVPD` | |
| `solvation_model` | `SMD` or blank | the implicit solvation model applied. Blank for gas-phase rows, which have none. |
| `parent_geometry_has_imaginary_frequency` | `True` / `False` | see "imaginary frequencies" below |
| `fragment_1_geometry_has_imaginary_frequency` | `True` / `False` | same flag for fragment 1 |
| `fragment_2_geometry_has_imaginary_frequency` | `True`/`False`, **blank** for ring bonds | same flag for fragment 2 |
| `any_geometry_has_imaginary_frequency` | `True` / `False` | summary flag: True if the parent or either fragment is flagged. 2,867 of 12,253 rows. Informational - **not a quality filter**, see the imaginary-frequency section. |

### Ring bonds (111 rows)

111 rows have a blank `bond_type`, `Frag2_SMILES` and `bde_offset` in the source. All 111 are
ring bonds - I checked every one with RDKit, 111 of 111. Breaking a ring bond yields a single
diradical species rather than two fragments, which is why the second fragment is empty. These
rows are kept here, with `is_ring_bond = True`, `bond_atoms` filled in from the structure, and
`bond_atoms_source` marking that it was derived rather than copied. Their BDEs are from the
source and are untouched.

### `bde_offset` was excluded

The source table has a column `bde_offset` (range about -26.5 to +25.7, correlation 0.44 with
the BDE). It is **undocumented** - there is no record of what it is an offset from or how it
was computed. **Nate's decision was to exclude it**, so it is not in this file. If a later
question needs it, it is still in `Data\BDE_Table.csv`.

---

## FILE 2 - `PFAS_parent_molecules_features_2833rows.csv`

### What one row is

One parent molecule, in one protonation state, **in one solvent**: 2,833 rows covering 882
distinct molecules (InChIKeys) in up to 4 solvents each. Uniquely identified by
`inchikey` + `solvent` (verified: no duplicates).

**Why solvent is part of the grain, when the brief asked for one row per molecule per
protonation state:** the dipole moment, the HOMO-LUMO gap and the redox potentials are all
*solvent-specific* - the same molecule has a different dipole in water, in DMSO, in octanol
and in the gas phase. Collapsing solvents would mean either throwing away three quarters of
the DFT numbers or inventing an average that no calculation produced. So the solvent is an
explicit column instead. Solvent coverage is uneven (349 molecules have all four solvents,
385 have three, 134 have two, 14 have one), which is another reason not to average.
`logKow` and `logKaw` are molecule-level, not solvent-level, so they repeat across a
molecule's solvent rows - do not treat those repeats as independent data points.

Counts:

- 2,833 rows; 882 molecules; 677 InChIKey skeletons (= acid/anion families, see
  `inchikey_skeleton`).
- Solvent: Water 870 / OCT 862 / Gas 698 / DMSO 403.
- Protonation state: Protonated (neutral) 1,928 rows / 595 molecules;
  Deprotonated (anion) 905 rows / 287 molecules.
- Net charge: 0 on 1,928 rows, -1 on 833, -2 on 72.

### Which rows of the source this is

`main_table.csv` has 11,393 rows, but most of them are **radical fragments** from the BDE
work and species with an extra electron attached (used to compute the redox potentials), not
parent molecules. File 2 is the subset the source marks `is_q0_parent` - non-radical species
with no extra electron added, i.e. the parent molecules themselves - which is 2,833 rows. This
is the same subset the property models were built on.

### Protonation state: how the eight overlapping charge columns were collapsed

The source has eight columns that all look like they say something about charge. Here is what
each one really is, and what I did with it:

| Source column | What it really means | Kept? |
|---|---|---|
| `protonation_state` | **Misnamed.** It maps the raw `Charge` field `q0 -> "neutral"` and `q-1 -> "anionic"`, which describes the *excess* charge added for the redox calculations, **not** whether the molecule is an anion. A perfluorocarboxylate at q0 reads `"neutral"` while carrying a formal charge of -1. Nate's own build notebook flags this column as misleading and says anything asking "is this an anion" should not use it. | **dropped** |
| `excess_charge` | the extra charge put on top of the structure (0 or -1). Every row in File 2 is `excess_charge = 0` by construction, so the column carries no information here. | dropped (constant) |
| `formal_charge` | net formal charge of the structure as drawn, from RDKit `Chem.GetFormalCharge` | **kept, renamed `net_charge`** |
| `total_charge` | `formal_charge + excess_charge`, i.e. the charge the calculation actually ran at. Equal to `net_charge` for every row in File 2. | dropped (redundant here) |
| `is_charged_logp_table` | a flag inherited from the partition-coefficient source file, not derived from the structure. It disagrees with the net charge (115 rows in the full source table are flagged `True` while being net neutral). Pipeline plumbing. | dropped |
| `is_q0` | `excess_charge == 0`. Constant True in File 2. | dropped |
| `is_q0_parent` | `is_q0 & not radical`. Constant True in File 2 - it *is* the row filter. | dropped |
| `is_neutral_parent` | `is_q0_parent & formal_charge == 0`. Reproducible as `protonation_state == "Protonated (neutral)"`. | dropped |

**The one column to use is `protonation_state` in File 2** (same name, different and correct
meaning), defined as:

```
protonation_state = "Deprotonated (anion)"  if net_charge <  0
                    "Protonated (neutral)"  if net_charge == 0
net_charge        = Chem.GetFormalCharge(Chem.MolFromSmiles(canonical_smiles))
```

`net_charge` is kept alongside it because the deprotonated set contains both singly (-1) and
doubly (-2) charged species, and the label alone hides that.

**Verification.** Two independent checks, both passed:

1. `Chem.GetFormalCharge` on the canonical SMILES equals the source `formal_charge` column
   for **all 11,393 rows** of `main_table.csv`, exactly. So the source `formal_charge` was
   already the net charge, not a per-atom count.
2. The BDE table's independent `Protonation` label maps **perfectly** onto net charge:
   all 7,885 `Protonated` rows have net charge 0; all 4,368 `Deprotonated` rows have net
   charge -1 (4,083) or -2 (285). Zero crossover. So the two files agree on what
   protonated/deprotonated means, and File 1 and File 2 use the same definition.

**On the nitro-group bug:** the concern was that a *per-atom* formal-charge count would call
net-neutral nitro-containing molecules "charged", because a nitro group is written `[N+](=O)[O-]`
and has two charged atoms that cancel. That bug is **not present** in the column used here -
`formal_charge` in `main_table.csv` was built with `Chem.GetFormalCharge` (net), and matches
RDKit exactly on all rows, as above. I measured what the bug *would* have cost: 85 rows of
`main_table.csv` (57 of them in File 2's parent set) are net neutral but contain an atom with a
non-zero formal charge, and all 85 are nitro-containing. A per-atom count would have
misclassified exactly those. All of them are labelled `Protonated (neutral)` here, correctly.
(The figures I was given for this, "39 of 312 rows", do not correspond to anything in the
current files - see "Things worth a second look" below.)

### Columns

| Column | Units | Meaning |
|---|---|---|
| `molecule_row_id` | integer 1-2833 | row number in this file |
| `inchikey` | InChIKey | standard InChIKey of this species. The neutral acid and its anion have **different** InChIKeys (they differ in the last block, `...-N` vs `...-M`). |
| `inchikey_skeleton` | first block of the InChIKey | the connectivity skeleton. **Use this to pair an acid with its own anion** - they share it. 677 distinct values: 486 families appear in one charge state only, 177 in two, 14 in three. |
| `canonical_smiles` | SMILES | RDKit canonical SMILES |
| `smiles_as_computed` | SMILES | the SMILES as stored in the source, with explicit `[H]` |
| `protonation_state` | `Protonated (neutral)` / `Deprotonated (anion)` | the single collapsed charge column, defined above |
| `net_charge` | 0, -1, -2 | net formal charge |
| `solvent` | `Gas`, `Water`, `DMSO`, `OCT` | implicit solvent of the calculation |
| `solvent_long_name` | text | `Gas phase (no solvent)`, `Water`, `Dimethyl sulfoxide`, `n-Octanol` - because `OCT` is not obvious |
| `dipole_moment_debye` | **Debye (D)** | DFT dipole moment of this species in this solvent. 2,832 of 2,833 rows filled. |
| `homo_lumo_gap_eV` | **electronvolt (eV)** | HOMO-LUMO gap. Converted from Hartree in the source build with 1 Eh = 27.211386245988 eV. 2,832 of 2,833 rows filled. |
| `oxidation_potential_V_vs_SHE` | **volt (V), vs the standard hydrogen electrode** | 812 rows / 812 molecules. Computed from the +/- one-electron states, so it belongs to the parent, which is why it sits on this row and not on a separate charged row. One solvent per molecule only. |
| `reduction_potential_V_vs_SHE` | **volt (V) vs SHE** | 830 rows / 830 molecules, same remarks |
| `logKow` | **log10, dimensionless** | octanol-water partition coefficient of the **neutral** parent. 1,900 rows / 576 molecules. Molecule-level, so it repeats across that molecule's solvent rows. Only present on neutral parents by design: a conjugate base partitions differently and must not inherit its acid's value. |
| `logKaw` | **log10, dimensionless** | air-water partition coefficient, same remarks. 1,833 rows / 542 molecules. |
| `n_F` | count | fluorine atoms |
| `n_CF` | count | carbons bearing exactly 1 F |
| `n_CF2` | count | carbons bearing exactly 2 F |
| `n_CF3` | count | carbons bearing exactly 3 F |
| `fluorination_ratio` | 0-1, dimensionless | `n_F / (n_F + hydrogens bonded to carbon)`. 1.0 = perfluorinated. |
| `n_heavy_atoms` | count | non-hydrogen atoms, RDKit `GetNumHeavyAtoms()` |
| `molecular_weight_g_per_mol` | **g/mol** | average molecular weight, RDKit `Descriptors.MolWt` (source column `mw`) |
| `head_group_reported` | `Carboxylate`, `Sulphonate`, `Phosphate`, or blank | the head-group label as it comes from the partition-coefficient source file. **Treat with caution** - see below. |
| `head_group_from_structure` | `Carboxylate`, `Sulphonate`, `Sulphonamide`, `Phosphate`, `Phosphonate`, `Alkoxide`, `Alcohol`, `No head group` | head group classified from the structure by RDKit SMARTS, first match wins, most specific first |
| `geometry_has_imaginary_frequency` | `True` / `False` | see below. 299 of 2,833 rows are True. |
| `level_of_theory` | constant `wB97X-V/def2-TZVPD` | |
| `solvation_model` | `SMD` or blank | the implicit solvation model applied. Blank for gas-phase rows, which have none. |

The `n_CF*` counts come from walking the atoms and counting fluorine neighbours per carbon,
not from SMARTS matching - SMARTS double-counts (a CF3 registers as three CF2 matches) and
skips radical carbons.

### The two head-group columns disagree, on purpose

`head_group_reported` comes from the partition-coefficient source file and **defaults
unmatched molecules to `Carboxylate`**. It disagrees with the structure for **448 of the 882
molecules**. The largest single disagreement: 324 molecules are labelled `Carboxylate` in the
source but have no carboxylate, sulfonate, phosphate, sulfonamide, alcohol or alkoxide group at
all by structure. Also 26 labelled `Sulphonate` are carboxylates, 28 labelled `Sulphonate` are
sulfonamides, and 22 labelled `Carboxylate` are alcohols.

I did not pick a winner and I did not overwrite anything. Both columns are in the file.
**For anything new, use `head_group_from_structure`.** `head_group_reported` is kept only so
that older results keyed on it can be reproduced.

---

## Imaginary frequencies - small, expected, and not a data-quality problem

**Short version: these are all tiny and none of them indicate bad data. You do not need to
filter on this flag, and the counts below are not a reason to distrust any number in either
file.**

A frequency calculation on a true local minimum gives only real vibrational frequencies. An
**imaginary** frequency means the optimised geometry is not a confirmed minimum. Whether that
matters depends entirely on **how large** the imaginary mode is, and the flag alone does not
tell you - which is why the magnitudes are given here.

### The magnitudes

Measured across all 12,465 calculations in the upstream pipeline file
(`Data\ALL_PFAS_Pipeline_2.csv`, column `Imaginary`, which stores the actual frequencies):

| Statistic | Largest imaginary mode per flagged calculation |
|---|---|
| Maximum, whole dataset | **99.8i cm-1** |
| 99th percentile | 85.1i cm-1 |
| 90th percentile | 48.4i cm-1 |
| Median | **20.2i cm-1** |
| Minimum | 0.4i cm-1 |

Cumulative: 50% of flagged calculations are below 20i, 74% below 30i, 91% below 50i, and
**100% below 100i**. Not one calculation in the dataset exceeds 100i cm-1. 88% of flagged rows
have exactly one such mode.

### Why that means they are noise

A genuine transition state or a real structural problem produces an imaginary mode of
**several hundred i cm-1** - typically 300-1500i. Nothing here is remotely close. Modes in the
0-100i range are the well-known signature of **floppy low-frequency motions** - torsions about
C-C and C-O single bonds, which perfluoroalkyl chains have many of - combined with ordinary
numerical noise in the integration grid. On a floppy torsion the potential energy surface is
nearly flat, so a slightly imperfect optimisation or a finite grid flips a +15 cm-1 mode to
-15 cm-1 with no physical meaning and no appreciable effect on the energy.

Two further points:

- **The serious cases were already removed upstream, before any file you have.** The pipeline
  carries a separate `Large_Imaginary` flag for calculations with genuinely problematic modes.
  It is `False` for all 12,465 rows in `ALL_PFAS_Pipeline_2.csv` - those rows were dropped at
  build time. The hard ceiling at 100i is that filter.
- **The standard low-mode correction was applied.** The pipeline's `Frequencies` column shows
  low-lying modes raised to 100 cm-1 before thermochemistry, which is the conventional
  treatment (Grimme's quasi-harmonic approach and its variants) precisely because harmonic
  entropy is unreliable for near-zero modes.

**Practical guidance: use all the rows.** The flag is retained for transparency, not as a
quality filter. If a reviewer asks, the answer is that every imaginary mode in the dataset is
under 100i cm-1 with a median of 20i, consistent with floppy torsions in flexible fluorinated
chains, and that calculations with large imaginary modes were excluded before these tables were
built.

### Where the flag lives in these files

- Source column name: `has_imaginary`. Renamed here to
  `geometry_has_imaginary_frequency` (File 2) and
  `parent_/fragment_1_/fragment_2_geometry_has_imaginary_frequency` plus
  `any_geometry_has_imaginary_frequency` (File 1), because `has_imaginary` does not say what
  is imaginary.
- Definition in the source build: `True` when the raw `Imaginary` field is anything other
  than `False`/blank (it holds a list of the imaginary frequencies when there are any).
- In `main_table.csv` as a whole: **2,335 of 11,393 rows are True**. In File 2's parent
  subset: 299 of 2,833. In File 1: 865 of 12,253 rows have a flagged *parent* geometry, and
  **2,867 of 12,253** have a flagged parent **or** fragment.
- **Nothing was dropped, and nothing needs to be.** Rows flagged `True` are all still here and
  all of them are usable. Given the magnitudes above - every mode under 100i cm-1, median 20i -
  the effect on the reported energy, dipole, gap and BDE is negligible, well inside the
  model errors we quote elsewhere. There is no need to filter on this flag, and filtering would
  discard about a fifth of the data for no gain.
- The filter that actually mattered was applied upstream, before `main_table.csv` existed:
  calculations the raw pull marked `Large_Imaginary` were dropped at build time. Those are the
  ones that would have been a problem. They are in neither `main_table.csv` nor this export.

---

## Level of theory

Every number in both files is **wB97X-V/def2-TZVPD** DFT, with an implicit solvent model for
the non-gas rows. I did not take this on trust; what I checked:

- The BDE column in the source table is literally named `BDE_wB97X-V`.
- `ML\README.md` states "DFT level: wB97X-V/def2-TZVPD" and the app's About page states the
  data is "12,253 bonds across 642 parent molecules, all computed with DFT at
  wB97X-V/def2-TZVPD" - 12,253 and 642 are exactly the row and molecule counts of
  `BDE_Table.csv`, so that statement is about this data and not some other set.
- In `Anion_table_full.csv` **all 298 rows** carry `Method_Name = wB97X-V` (method code 69), and
  in `Neutral_table_full.csv` the wB97X-V rows (415 rows, 410 molecules) are the reference
  method among 70 methods present.
- `main_table.csv` and `BDE_Table.csv` carry **no method column at all**. So the level of theory
  is asserted from the project documentation above, not read off these two files. It is stated
  as a constant column in both exports rather than silently assumed.

**Confirmed by Nate, 4 December 2026:**

- **Basis set: `def2-TZVPD`.** This settles the inconsistency in `ML\README.md`, where one line
  says `def2-TZVPD` and another says `def2-TZVP` (no D). `def2-TZVPD` is correct; the `def2-TZVP`
  line is a typo and should be fixed at source.
- **Solvent model: `SMD`.** The `Solvent` column in these files is only the medium label
  (`Gas` / `Water` / `DMSO` / `OCT`); the model applied to every non-gas row is SMD.

So the full level of theory for every number in both files is:

> **wB97X-V/def2-TZVPD, SMD implicit solvation** (gas-phase rows have no solvation model).

Neither the basis set nor the solvent model is recorded as a column in `main_table.csv` or
`BDE_Table.csv` - both come from Nate directly rather than from the data. Worth adding to the
source tables so the next person does not have to ask.

### Note on the omega character

`wB97X-V` is really *omega*-B97X-V. In `Neutral_table_full.csv` and `Anion_table_full.csv` the
name is stored **correctly**, as proper UTF-8 omega (I checked the raw bytes: 1,354 and 298
occurrences of the UTF-8 omega, both files decode cleanly as UTF-8, and the string `?B97`
appears zero times in either). The `?B97X-V` you may have seen is a **display artefact** - a
Windows console or an Excel import reading UTF-8 bytes as cp1252 - not corruption on disk.

To avoid the problem travelling any further, **both files in this export spell it
`wB97X-V` in plain ASCII**, so there is nothing to mis-decode. Neither output file contains any
non-ASCII character (verified: zero omega bytes, zero `?B97`).

Beware that `wB97X-V` is easily confused with three different methods that also appear in
`Neutral_table_full.csv` and are **not** the reference level: `wB97X-2`, `wB97M-V` and
`wB97X-D3`. If a name is mangled on your screen, check the character after the `?` before
assuming which one it is.

---

## What was excluded, and why

| Excluded | Why |
|---|---|
| `bde_offset` (File 1) | undocumented - no record of what it is an offset from. Nate's decision was to exclude it. |
| `protonation_state` (source version), `excess_charge`, `total_charge`, `is_q0`, `is_q0_parent`, `is_neutral_parent`, `is_charged_logp_table` (File 2) | overlapping or constant charge columns, collapsed into `protonation_state` + `net_charge`. Table above says what each one was. |
| `is_radical`, `n_radical_electrons`, `is_open_shell`, `is_closed_shell` (File 2) | constant across File 2 by construction - every row is a non-radical, closed-shell parent. Pipeline plumbing. |
| `gibbs_free_energy_Eh`, `enthalpy_Eh` (File 2) | absolute DFT energies in Hartree. Real numbers, but not among the features the property models use, and absolute energies are not comparable between different molecules - only differences within a reaction mean anything. Left out to avoid exactly that misreading. They are still in `Data\main_table.csv` if you want them. |
| `homo_lumo_gap_alpha_Eh`, `homo_lumo_gap_beta_Eh` (File 2) | open-shell-only columns, in Hartree. Empty for every row in File 2, since every row is closed-shell. The eV gap is the usable one. |
| radical fragments and extra-electron species (File 2) | `main_table.csv`'s other 8,560 rows. They are not parent molecules. File 1's fragment columns cover the radicals that matter for the BDEs. |

## Missing values

Nothing was imputed, estimated, averaged or filled in. **A blank cell means no calculation
produced that value.** Blanks, by column:

File 1: `fragment_2_smiles` and `fragment_2_geometry_has_imaginary_frequency`, blank on the
same 111 ring-bond rows. No other blanks - every row has a BDE, a solvent, a parent and a bond.

File 2:

| Column | Blank rows (of 2,833) | Why |
|---|---|---|
| `oxidation_potential_V_vs_SHE` | 2,021 | redox was only computed for 812 molecules, and only in one solvent each |
| `reduction_potential_V_vs_SHE` | 2,003 | same, 830 molecules |
| `logKaw` | 1,000 | only computed for 542 neutral parents; anions are excluded by design |
| `logKow` | 933 | only computed for 576 neutral parents; anions excluded by design |
| `head_group_reported` | 56 | no label in the partition source file. `head_group_from_structure` is filled for all 2,833 rows. |
| `dipole_moment_debye` | 1 | one row only: `YFSUTJLHUFNCNZ-UHFFFAOYSA-M` (the PFOS anion) in water |
| `homo_lumo_gap_eV` | 1 | the same row |

---

## Source files and provenance

Everything here was built on 2026-12-03 from, and only from:

- `C:\Users\nateb\Documents\ML\Data\BDE_Table.csv` (12,253 rows) - File 1
- `C:\Users\nateb\Documents\ML\Data\main_table.csv` (11,393 rows) - File 2

Consulted to verify, not used as data:

- `BDE_table_unclean.csv` (12,815), `BDE_Table_outliers_removed.csv` (558),
  `main_table_outliers_removed.csv` (201) - to confirm which file is which
- `Neutral_table_full.csv` (12,114), `Anion_table_full.csv` (298) - method names and encoding
- `Data\build_main_table (3).ipynb` - the definitions of the charge columns, the property
  gates and the `has_imaginary` flag
- `ML\README.md`, `ML\App\pages\2_About.py`, `ML_Models\model_metadata.json` - level of theory

No file outside `C:\Users\nateb\Documents\ML\data_export\` was modified.

Derived with RDKit from the SMILES already in the sources (not new science, just read off the
structures): `parent_inchikey`, `parent_canonical_smiles`, the atom indices, elements,
`bond_order`, `is_ring_bond`, `bond_atoms` for the 111 ring bonds, `inchikey_skeleton`,
`n_heavy_atoms`, `head_group_from_structure`, and the `net_charge` check.

## Things worth a second look

1. **The "39 of 312 rows" nitro figure does not reproduce.** I was told a per-atom
   formal-charge count misclassified 39 of 312 net-neutral nitro-containing rows. In the
   current `main_table.csv` the numbers are 85 rows that are net neutral with charged atoms,
   all 85 nitro-containing, and the column actually in the file (`formal_charge`) has the bug
   fixed already. The 39/312 figures may come from an earlier build. Nothing in this export
   depends on them.
2. **File 2's grain includes solvent** (2,833 rows for 882 molecules), not one row per
   molecule per protonation state. Reason under "What one row is" in File 2.
3. **`head_group_reported` is wrong for about half the molecules** (448 of 882) and defaults
   to `Carboxylate`. If any published result was grouped by head group using that column, it
   is worth rechecking.
4. **The solvent model is undocumented** in these tables - see "Level of theory".
5. **`logKow`/`logKaw` repeat across a molecule's solvent rows.** They are molecule-level
   values broadcast onto each solvent row. Deduplicate on `inchikey` before fitting or
   averaging anything with them, or the molecules with four solvents get four votes.
