# Tier-1 endpoint rebuilds

One notebook per Tier-1 endpoint. Each rebuilds the published model on its published split,
then adds Nate's seven DFT-derived features as a separate section, then goes off-leash to try
to beat both.

```
rebuilds/
  notebooks/     01..15, one per endpoint, executed with outputs embedded
  lib/           shared code - see below
  cache/         predicted DFT features per endpoint/split (parquet). Delete to recompute.
  results/       per-endpoint CSV + JSON, the cross-endpoint summary, execution logs
  REPORT.md      the write-up: what was done, why, and what came out
```

## lib/

| file | what it is |
|---|---|
| `pfas_dft_features.py` | **The piece that makes this possible.** Generalises Nate's own `predict_props.py` and `bde_predict_scalars.py` so the seven DFT models can score an arbitrary SMILES list instead of one hardcoded 50-molecule file. Featurisation, protonation/solvent conventions and the bond-indexing convention are carried over unchanged. Adds an applicability-domain similarity per property. |
| `endpoints.py` | Registry of all 15: data location, citation, published figure, split provenance, and the caveat that applies to each. |
| `datasets.py` | Loaders returning the **shipped** split wherever one exists. CAS→SMILES resolution for the two endpoints that ship identifiers rather than structures. |
| `evaluate.py` | Scoring. Everything is reported three ways — overall, fluorinated, and the run ≥ 4 PFAS cell. Rule 16 run calculation included. |
| `featcache.py` | Content-hashed cache so the DFT features are computed once per endpoint, ever. |
| `make_notebook.py` | Generates all 15 notebooks from the registry. Edit this, not the notebooks, if the structure needs to change. |

## Notebook structure (identical in all 15)

- **Section A — reproduce the published model.** Cites the source, states the published figure, rebuilds on the shipped split, and says plainly whether it reproduced. Where no published metric exists, the notebook says so and *establishes* the first baseline instead of pretending to reproduce one.
- **Section B — add the DFT features.** Same model, same split, only the feature set changes. Preceded by an applicability-domain report, because a feature predicted outside its training domain is a guess with a number attached.
- **Section C — free rein.** Any model, any features.
- **Results.** Best per subset, written to `results/`.

## Running them yourself

The notebooks run in this container as written. To run them on your own machine you need
`pip install rdkit xgboost scikit-learn pandas pyarrow openpyxl jupyter`, and to point
`PFAS_MODELS` at your `ML_Models` folder. Everything else is path-configurable by environment
variable (`OPERA_DIR`, `FANG_DIR`, `NICEATM_DIR`, `THYROID_DIR`, `HODNE_DIR`).

## Not done

`14_atmospheric_oh_rate` is generated but **not executed**: it needs the Vreact deposit
(Zenodo 10.5281/zenodo.17141364, CC BY 4.0, 1.8 MB), which is a download and therefore yours to
authorise. It is the most reproducible published model in the whole map — split, weights and
environment file all ship — so it is worth having.
