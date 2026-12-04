# Campaign 26 — where every headline number comes from

Written for the audit. Every number in the report can be re-derived from the
files named here; nothing was typed in by hand.

## The chain

```
lib/endpoints.py  +  lib/datasets.py          the data, unchanged
lib/protocol.py                              Butina clustering, head-group SMARTS
campaign26/lib26.py                          splits, scoring (adds MAE/IQR), aggregation
campaign26/feasibility26.py                  which family holdouts are legitimate
campaign26/run_classical.py                  independent tier, 6 seeds   -> results/*__classical.csv
campaign26/run_gnn.py                         graph tier, 6 seeds        -> results/*__gnn.csv
campaign26/aggregate26.py                    the tables
campaign26/show_tables.py                    TABLES.txt, the quotable form
```

## Raw, per-seed, on disk

| file | holds |
|---|---|
| `results/<endpoint>__<mode>__<param>__classical.csv` | one row per arm x seed x track x subset, with n, r2, rmse, mae, mae_over_iqr, obs_iqr, seed, seed_group |
| `results/<endpoint>__<mode>__<param>__classical_preds.npz` | `obs`, `smiles`, `leaked`, `family`, and one prediction vector per `claude_<arm>\|seed<N>` |
| `results/<endpoint>__<mode>__<param>__gnn.csv` | same schema, graph arms |
| `results/<endpoint>__<mode>__<param>__gnn_preds.npz` | `obs`, `smiles`, `leaked`, `domain_sim`, `family`, one vector per `<arm>\|seed<N>`, plus `<arm>\|ensemble` |
| `CAMPAIGN26_ALL.csv` | every row of every unit concatenated, with `source_file` |
| `CAMPAIGN26_AGG.csv` | mean/sd per endpoint x split x arm x track x subset x seed_group |

To re-derive an arm's mean and sd independently: take the per-seed rows for that
`(endpoint, split_mode, split_param, model, track, subset)` from
`CAMPAIGN26_ALL.csv`, split on `seed_group`, and take mean and sample sd of
`rmse`. To go behind the scores entirely, recompute them from the `_preds.npz`
vectors against `obs`.

## Which table answers which question

| claim | file | columns |
|---|---|---|
| cluster-out, graph tier vs its own control | `CLUSTEROUT_TABLE.csv` (fluorinated), `CLUSTEROUT_TABLE_alltier.csv` (all) | `gnn_best`, `gnn_best_rmse` ± `gnn_best_rmse_sd`, `control_gnn_rmse` ± `control_gnn_rmse_sd`, `gnn_best_beats_control` |
| cluster-out, graph vs classical on identical rows | same files | `classical_best*`, `gap_pct`, `gap_vs_control_sd`, `gap_vs_pooled_sd`, `winner`, `verdict` |
| LOSO, per held-out family | `LOSO_TABLE.csv`, `LOSO_TABLE_alltier.csv` | one row per (endpoint, family); `gnn_best_mae`, `gnn_best_mae_iqr`, `obs_iqr`, `gnn_best_beats_control`, and the `*_heldback` columns for seeds 47-49 |
| job 2: both families carry spread | `JOB2_MULTISEED_TABLE.csv` | `classical_rmse` ± `classical_rmse_sd` vs `gnn_rmse` ± `gnn_rmse_sd`, `gap_vs_pooled_sd`, `verdict_now`, `contradicts_baseline` |
| split sizes, leakage, IQRs | `SPLIT_CHECK.csv` | per unit |
| which family holdouts are legitimate | `CAMPAIGN26_FEASIBILITY.csv` | `n_held`, `n_held_zero_fluorine`, `mean_nF`, `all_members_fluorinated` |

The graph-tier rows in `JOB2_MULTISEED_TABLE.csv` are NOT refits. They are read
from `baseline/results/<endpoint>_baseline.csv`, which already ran the graph arms
multi-seed on the same shipped split. `n_classical` and `n_gnn` are both printed
so a row-count mismatch between the two sides cannot hide.

## The decision rule, stated once

A gap is called a `win` only when it clears BOTH
`gap / sd(loser)` > 1 and `gap / sqrt(sd_a^2 + sd_b^2)` > 1.
Otherwise `inside spread`. Where NEITHER side has a usable sd the verdict is
`inside spread (no spread available)` — with no spread to clear, nothing is a
win. An arm fitted at one seed reports `sd = NaN`, not 0: its spread is unknown,
not measured to be zero. RidgeCV and SVR are deterministic and genuinely show
sd 0 across these seeds, which is reported as 0 only when `seeds` > 1.

## Seeds

42, 43, 44 selected on; 47, 48, 49 held back and never selected on. Arms are
chosen on the select group and the held-back group is then reported for that
already-chosen arm (`_heldback` columns). The full protocol is 42-46 / 47-51;
three of each was what the machine's spare capacity allowed, and it is a coarser
sd than five would give.

## Two caveats that travel with the numbers

1. `claude_blend`'s sd is a LOWER BOUND. Its NNLS weights are fitted once per
   split instance and held fixed while the base models are refitted per seed, so
   its spread covers the fits and not the weight selection. `blend_weights_source`
   in each CSV records where the weights came from. The per-model arms
   (`claude_ridge` … `claude_svr`) have complete spread.
2. On a family holdout, R2 is measured against the variance of ONE chemical
   family, which is narrower than the dataset's — `obs_iqr` vs the endpoint's
   full IQR in `SPLIT_CHECK.csv` shows how much narrower. R2 there can be
   negative while MAE is unremarkable. MAE/IQR is the column to read.

## Known defects found and fixed during the campaign

- `lib/protocol.py`'s FTS SMARTS matched any alkanesulfonic acid, so CHES
  buffer, taurine and ethanesulfonic acid were labelled FTS and FTS is tested
  first. All 39 molecules the old pattern called FTS in this pooled data contain
  zero fluorine. Fixed upstream 2026-12-04 to anchor on the perfluorinated
  carbon. Consequence for this campaign: **no FTS holdout was ever fitted**, and
  with the fixed classifier no endpoint has a feasible FTS holdout at all.
  `campaign26/CAMPAIGN26_FEASIBILITY.csv` is recomputed from the fixed
  classifier and rejects any "PFAS subclass" containing a non-fluorinated
  member; `lib26.split_instances` reads that file in preference to
  `baseline/SPLIT_FEASIBILITY.csv`, which was built with the broken pattern.
- `aggregate26._verdict` returned `win` for any positive gap when both sides had
  sd 0 or NaN, because the pooled sd went NaN and both criteria evaluated to
  +infinity. A gap of 1e-9 passed. It fired once, on a one-seed smoke-test row
  for `radiative_efficiency__cluster_out__fold0`; that output was deleted and
  the unit refitted at six seeds.
- The `headgroup` column in `main_table.csv` was NOT used anywhere in this
  campaign. `lib26.load_pooled` assigns `head_group` from
  `protocol.family_labels`, i.e. the SMARTS classifier.
