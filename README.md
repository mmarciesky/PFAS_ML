# PFAS screening platform

DFT data on PFAS and fluorinated compounds, seven machine-learning surrogate
models trained on it, and a Streamlit app that predicts those properties from a
SMILES string alone.

**Level of theory for every number in this repository:** wB97X-V/def2-TZVPD with
SMD implicit solvation. Gas-phase rows have no solvation model.

---

## Where things are

| Folder | What it holds |
|---|---|
| **`Data/`** | The DFT database. `BDE_Table.csv` (12,253 bonds, 642 parent molecules) and `main_table.csv` (11,393 species rows) are the clean tables everything else is built from. |
| **`ML_Models/`** | The seven trained property models the app loads, plus the notebooks that build them. |
| **`App/`** | The Streamlit app. Entry point is `App/Home.py`. |
| **`src/`** | Shared helpers used by the app and the notebooks. |
| **`data_export/`** | Clean, fully documented extracts of the DFT data for collaborators. **Start here if you want the data rather than the code.** |
| **`research/`** | Endpoint modelling. Not part of the app and not needed to run it. |
| **`_abandoned/`** | Superseded work. Kept on disk, not tracked by git. |

### A warning about the filenames in `Data/`

`BDE_Table_outliers_removed.csv` and `main_table_outliers_removed.csv` are **the
lists of rows that were taken out**, not cleaned tables. They carry the same
column names as the real tables, which is exactly why they mislead. The clean
tables are `BDE_Table.csv` and `main_table.csv`. `data_export/README.md` has the
full accounting, with row counts that reconcile.

---

## The seven models

XGBoost on Morgan fingerprints (r=2, 2048 bits) plus categorical flags, and for
several, the full RDKit 2D descriptor block. Grouped cross-validation on
InChIKey, so no molecule appears in both training and test.

| Model | Holdout MAE | Holdout R² | File prefix |
|---|---|---|---|
| Bond dissociation energy | 1.07 kcal/mol | 0.984 | `xgboost_bde_model_optimized.pkl` |
| HOMO-LUMO gap | 0.193 eV | 0.958 | `homo_lumo_gap_*` |
| Dipole moment | 0.927 D | 0.943 | `dipole_moment_*` |
| Oxidation potential | 0.233 V | 0.870 | `oxidation_potential_*` |
| Reduction potential | 0.243 V | 0.704 | `reduction_potential_*` |
| log Kow | 0.27 log units | 0.913 | `logKow_*` |
| log Kaw | 0.60 log units | 0.946 | `logKaw_*` |

Each property model is four files — `*_model.pkl`, `*_encoders.pkl`,
`*_training_fps.pkl`, `*_metadata.json` — and the app needs all four. The
metadata carries the conformal prediction intervals and the
applicability-domain threshold.

**Two notes on reading these numbers.**

They measure each model against *the DFT it reproduces*, not against experiment.
They are surrogate fidelity. For how the DFT itself compares to measured values,
see `research/partition_benchmark/`.

Reduction's low R² is a property of the target, not a weakness of the model.
Reduction potentials span only 0.65 V across this set, so the same absolute
error consumes a far larger share of the range than oxidation's does. In volts
the two models are nearly identical.

---

## `research/` — endpoint modelling

Separate from the platform above: predicting toxicity and physical-chemistry
endpoints, and testing whether the DFT features help.

| Folder | What it is |
|---|---|
| `research/endpoint_campaign/` | Fifteen endpoints: data collection, published-model rebuilds, honest-split evaluation, DFT-feature ablations. *(currently still at `Fables_attempt/` — see Still to do)* |
| `research/ld50_toxicology/` | Acute oral LD50, the first endpoint attempted, with the source papers. |
| `research/pm7_benchmark/` | The measurement that retired the PM7 transfer-learning route. |
| `research/partition_benchmark/` | logKow and logKaw against experiment and against COSMO-RS. |

### Headline findings

- **PM7 is too noisy to serve as a feature.** A BDE feature stays useful up to
  0.5–3.5 kcal/mol of random error. PM7 carries 7.29 kcal/mol of irreducible
  scatter after the best linear correction, GFN2-xTB 12.37 — both past the point
  where the feature is worse than no feature at all. PM7 is *fine* for zero-point
  energy and entropy (affine R² above 0.99). It fails on exactly the two
  properties this project needed: bond dissociation energy and dipole.
- **The published splits leak.** They are random, so structural near-twins
  straddle train and test. Under leave-whole-cluster-out splits (Butina, Tanimoto
  0.6 on ECFP4) the DFT features survive in the winning arm on 1 of 13 endpoints,
  against 4 of 14 on the random splits. That collapse is roughly the size of the
  leak.
- **Where the DFT features do earn their place:** on fluorinated molecules, for
  volatility endpoints. Vapour pressure improves 4.5% and boiling point 4.0%
  inside the strongest classical model, both clearing seed spread.

---

## Quick start

```bash
git clone https://github.com/mmarciesky/PFAS_ML.git
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Run the app:**

```bash
streamlit run App/Home.py
```

`App/Home.py` is the entry point: it builds the navigation and routes to the
pages in `App/pages/`. Running a page file directly will load that one page
without the navigation around it.

**Predict BDEs from the command line:**

```bash
python predict.py --input Data/Test_ML.csv --output results/test_output.csv \
                  --visualize results/figures --validate --verbose
```

Or use the notebook version, `Production_PFAS_BDE_Predictor.ipynb`.

### Input format

A CSV or Excel file with a `SMILES` column:

```csv
SMILES,name,solvent
C(C(C(F)(F)F)(F)F)(F)F,PFBA,water
FC(F)(F)C(F)(F)C(F)(F)F,PFHxA,gas
CC(C(=O)O)C(F)(F)F,TFA,water
```

`SMILES` is required. `solvent` (`gas` or `water`, default `gas`) and `name` are
optional.

### `predict.py` options

```
required:
  --input INPUT          CSV/Excel file with a SMILES column
  --output OUTPUT        CSV file for predictions

optional:
  --verbose, -v          Detailed progress
  --visualize DIR        Save molecule images with BDE labels
  --validate             Compare predictions to DFT reference data
```

Output is a CSV with one row per bond: `Parent_SMILES`, `Frag1_SMILES`,
`Frag2_SMILES`, `Bond_ID`, `solvent`, `Predicted_BDE`.

---

## Reproducibility

Results can shift slightly across package versions because of numerical
precision in the underlying libraries (NumPy BLAS, XGBoost internals). Pin with
`requirements.txt` to reproduce exactly.

The deployed model files are tracked in git despite the blanket `*.pkl` ignore
rule, because a fresh clone cannot run without them. **If you add a model, check
it is not silently ignored before assuming it was committed.**

---

## Still to do

- `Fables_attempt/` is the endpoint campaign and belongs at
  `research/endpoint_campaign/`. The move is pending because long-running jobs
  currently hold files open in it.
- Gas-phase DFT bond dissociation energies for the fluorinated LD50 set. This is
  the gap PM7 was meant to fill, and the reason the PM7 result matters.
- Atmospheric OH rate is the one endpoint of the fifteen with no data yet.
- Per-atom partial charges as graph-network node features. Prefer Hirshfeld or
  CM5 over Mulliken or Löwdin, which are strongly basis-set dependent and
  especially unreliable with a diffuse basis like def2-TZVPD.

---

## Citation

**App:** Marciesky, M. *PFAS BDE Predictor* (v0.1-preliminary). 2026.
[GitHub](https://github.com/mmarciesky/PFAS_ML) — DOI forthcoming.

**Database:** *PFAS Quantum Chemistry Database.*
[GitHub](https://github.com/mmarciesky/PFAS_Database) — DOI forthcoming via
Zenodo.

## Acknowledgments

Developed with the support of the Ng Lab and Keith Lab at the University of
Pittsburgh.

## License

MIT License
