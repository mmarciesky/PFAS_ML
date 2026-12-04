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

## What's coming: endpoint prediction

The seven models above predict molecular properties. The next layer predicts the
**endpoints** that decide whether a replacement candidate is actually viable —
toxicity, environmental fate, persistence — using those properties as features
alongside the molecular graph.

Fifteen endpoints are in development:

| Group | Endpoints |
|---|---|
| **Physical / environmental fate** | boiling point, melting point, vapour pressure, water solubility, solubility at pH 6.8, radiative efficiency, atmospheric OH rate |
| **ADME** | fraction unbound, plasma protein binding (human and rat), HLM clearance, RLM clearance, MDR1 efflux |
| **Toxicity** | acute oral LD50, thyroid in vitro |

Every model is evaluated on leave-whole-cluster-out splits (Butina clustering,
Tanimoto 0.6 on ECFP4) rather than random splits, so the test set contains no
structural near-twins of anything in training. That is the situation the platform
actually faces: a replacement candidate nobody has measured before.

That work lives under `research/`, which is not needed to run the app:

| Folder | What it is |
|---|---|
| `research/endpoint_campaign/` | The fifteen endpoints: data collection, model building, evaluation. *(currently still at `Fables_attempt/` — see Still to do)* |
| `research/ld50_toxicology/` | Acute oral LD50, the first endpoint attempted, with source papers. |
| `research/partition_benchmark/` | logKow and logKaw checked against experimental values. |
| `research/pm7_benchmark/` | Level-of-theory benchmarking for the feature set. |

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

**The endpoint models are the work.** Fifteen endpoints, each needing data
collection, curation, model building and evaluation on honest splits. That is by
far the largest remaining effort and it is what turns the seven property models
into an actual screening tool. See *What's coming* above.

Supporting that:

- Gas-phase DFT bond dissociation energies for the fluorinated LD50 set.
- Atmospheric OH rate, the one endpoint of the fifteen with no data yet.
- Per-atom partial charges as graph-network node features, to give the networks
  charge information the current molecule-level features cannot carry.

Housekeeping: `Fables_attempt/` is the endpoint campaign and belongs at
`research/endpoint_campaign/`. The move is pending because long-running jobs
currently hold files open in it.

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
