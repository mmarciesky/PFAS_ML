# Round 25 - Per-bond BDE as a graph edge feature, and transfer learning

**Status: methodology final, results being filled as runs complete.**

## The question

Rounds up to 24 tested the seven DFT-property models as *molecule-level scalars*
appended to a feature matrix. For six of the seven that is the natural
representation - logKow, logKaw, dipole moment, the two gaps, and the two redox
potentials are each one number per molecule.

BDE is not. The BDE model predicts a value *per bond*. To use it as a scalar
feature the previous rounds compressed it into 75 aggregates - `bde_min`,
`bde_softmin`, `CF_min`, `n_below_90`, and so on. Every one of those throws away
**which** bond carries which strength.

That compression is a plausible explanation for the round-24 result that the BDE
block was the single worst-behaved feature set: it was catastrophic inside
OPERA's kNN (+33% and +38% RMSE, a dimensionality artefact) and it was the block
that turned a set of individually-helpful features into a harmful bundle
(+4.8% when all 82 were used together).

A message-passing network can carry the BDE on the edge it belongs to. This
round tests whether the aggregation - not the BDE model - was the bottleneck.

## What was built

### Graph construction (`lib/graph_features.py`)

Graphs are built on `_canon_with_H(smiles)`, the same molecule the BDE
enumerator uses, so bond indices line up with predicted values. Explicit
hydrogens are kept as nodes, which is wanted here: C-H bonds carry real BDE.

**Node features (33 dims):** element one-hot (11 + other), degree one-hot (6 +
other), hybridisation one-hot (6 + other), formal charge, aromaticity, ring
membership, total H count, radical electron count, atomic mass, Gasteiger
partial charge.

**Edge features (21 dims):** bond type one-hot (4 + other), conjugation, ring
membership, stereo flag, bond element-pair one-hot (10 + other: C-C, C-F, C-H,
C-O, C-N, C-S, C-Cl, H-O, H-N, F-S), **the predicted BDE for that bond**
(centred at 100, scaled by 25 kcal/mol), and a **`bde_known` flag**.

**Why the flag matters.** `_enumerate_bonds` scores only single bonds whose
removal splits the molecule into two fragments. Every ring bond therefore has no
BDE: benzene comes back with six scored C-H bonds and six unscored ring bonds.
Without an explicit known/unknown flag the network reads a missing value as a
weak bond. The smoke test asserts that the flag column agrees with the scored
count on every molecule.

**Verification that the values land on the right bonds** (`smoke_graph.py`):

| molecule | C-F | C-C backbone | other |
|---|---|---|---|
| PFOA | 107.7-124.3 | 80.9-91.9 | C-O 103.5 |
| PFOS | 111.6-124.4 | 84.9-92.1 | **C-S 62.6** |
| 6:2 FTS | 111.7-123.7 | 84.7-96.9 | **C-S 80.0**, C-H 102.0-102.5 |
| benzene | - | - | C-H 114.3 (6 ring bonds unscored) |
| ethanol | - | C-C 94.9 | C-O 99.2, C-H 100.2-105.1 |

The C-F / C-C separation is the PFAS persistence story on the correct bonds.
PFOS's weakest bond is its C-S at 62.6 kcal/mol, 20 kcal/mol below anything
else in the molecule, which is the known initiation site for PFOS degradation;
6:2 FTS has a C-S at 80.0 and C-H bonds in its ethylene spacer, the known
fluorotelomer weak point. These are distinctions no molecule-level aggregate
preserves.

**Confidence in the edge values.** From the round-3 parent-level holdout
(`audit3/30_bde_error_by_bondtype.csv`), MAE by bond type: C-F 1.02 kcal/mol
(n=721), C-C 0.90 (n=616), C-H 0.88 (n=95), C-O 1.35 (n=179), C-S 1.13 (n=51).
The only unreliable class is F-S (MAE 21.0, n=2, and 6 rows in the whole table).
So the edge feature carries real signal rather than noise.

### Architecture (`lib/gnn.py`)

A custom `EdgeConv`, not an off-the-shelf layer, because the hypothesis requires
the edge feature to enter the message directly:

```
message(x_i, x_j, e_ij) = MLP([x_i || x_j || e_ij])
update(x)               = LayerNorm(x + MLP([x || aggregated_message]))
```

`NNConv` would also condition on edges but builds an `[in x out]` weight matrix
per edge - 65k values per edge at hidden=256. Concatenation is far cheaper and
lets the BDE modulate every message its bond participates in.

Readout concatenates add-, mean- and max-pooling (3 x hidden), then optionally
concatenates a molecule-level block, then a 3-layer MLP head. Encoder and head
are separate modules so a pretrained encoder can be reloaded under a fresh head.

Defaults: hidden 128, 4 layers, dropout 0.1, AdamW lr 1e-3, Huber loss on
standardised targets, gradient clipping at 5.0, `ReduceLROnPlateau`, early
stopping with patience 40 on a fixed 10% validation carve-out of the training
split. Targets standardised on train only. Predictions averaged over seeds.

### The arm matrix (`gnn_run.py`)

Five arms, identical architecture, identical shipped split, differing only in
what the model is told:

| arm | per-bond BDE on edges | molecule-level block at readout |
|---|---|---|
| `gnn` | no | - |
| `gnn+dft` | no | 7 DFT scalars |
| `gnn+bdescalars` | no | 75 aggregated BDE scalars |
| `gnn+bde` | **yes** | - |
| `gnn+bde+dft` | **yes** | 7 DFT scalars |

**`gnn+bdescalars` versus `gnn+bde` is the controlled test.** Same underlying
information from the same BDE model, same architecture, same split - only the
representation changes. If per-bond wins, the aggregation was the bottleneck.

Scoring is the project's standard three tiers: overall, fluorinated, and the
run>=4 PFAS cell, because a model can win the first and lose the third.

### Transfer learning (`pretrain.py`)

**Corpus choice.** The DFT `BDE_Table.csv` has 12,253 rows but only **642 unique
parent molecules** (627 in water). That is far too few to pretrain an encoder on
without memorising, so it is used as an independent check rather than as
pretraining data. Pretraining instead uses the USPTO PATENTS melting-point
corpus (CC0, already on disk): 222,082 rows parse to usable numeric values after
dropping censored entries (`>300`, `~`) and taking range midpoints, of which
**44,553 contain fluorine**. The subsample keeps every fluorinated molecule, so
the pretraining corpus is deliberately fluorine-rich.

**A convention discovered while mapping ground truth.** `BDE_Table.csv`
`Bond_Index` is indexed against `Chem.AddHs(Chem.MolFromSmiles(parent))` with no
canonicalisation - 99.3% element-pair agreement, versus 90.9% for the
canonicalised `_canon_with_H` used elsewhere, because canonicalisation reorders
bonds. This is **not** a defect in the existing pipeline: the XGBoost model keys
off fragment fingerprints, and canonicalisation changes bond *ordering* without
changing the set of bonds or their fragments, so predictions are unaffected. The
convention matters only when mapping stored ground-truth values onto a graph,
which is why `mol_raw_addH` exists.

**Two pretraining tasks:**

1. *Graph-level* - melting point on PATENTS. Generic structure-to-property
   pretraining at scale.
2. *Edge-level* - per-bond BDE, with the BDE **held out of the edge features**
   because it is the label. An encoder pretrained this way is bond-aware with no
   XGBoost call at inference, which matters for the screening platform. Labels
   at scale come from distilling the XGBoost model over PATENTS structures; this
   is distillation, not ground truth, and is recorded as such in the run
   metadata.

Transfer arms re-initialise the encoder from a saved checkpoint, either
fine-tuned or frozen (head-only training).

## Cost on the RTX 5080

Measured, not estimated:

- **Peak VRAM 0.12-0.13 GB** of 15.9 available, at hidden 128 / batch 64.
- **One endpoint arm-seed: 52-105 s** (78-154 epochs before early stopping).
- Per-bond BDE featurisation: **68,508 bonds over 4,076 molecules in 19 s**
  (~4.7 ms/molecule on OPERA-sized molecules; slower on drug-sized PATENTS
  structures).
- The seven DFT scalars are the expensive featurisation step, not the BDE, and
  are parquet-cached by content hash.

## Results

*(filled in as runs complete - see `results/GNN_SUMMARY.txt` for the live
numbers and `results/GNN_ALL.csv` for every row)*

### Boiling point, 5 seeds

Pending.

### Cross-endpoint

Pending.

### Transfer learning

Pending.

## Caveats carried forward

- The PFAS cells are small: BP 15, thyroid 14, RE 12, MP 5, VP 4, LD50 3, FU 3.
  A percentage change on n=15 is a weak estimate, and the seed spread needs to
  be reported alongside it.
- An earlier round reported a boiling-point PFAS improvement of -48% that was an
  artefact of comparing the best arm of one model family against the best arm of
  another. Every comparison in this round is within one architecture, changing
  one thing at a time, for exactly that reason.
- Published-model comparisons remain against the shipped OPERA splits. The GNN
  beats the published RMSE substantially, but most of that is the model change,
  as established in round 24; the feature question is answered by the
  within-architecture arms, not by the gap to the published number.
