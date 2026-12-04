
---

## 2026-12-04 — Campaign 26: the honest splits (cluster-out, leave-one-subclass-out) and spread on both model families

Two pieces of machinery that had been implemented in `lib/protocol.py` and never
fitted against — Butina cluster-out and leave-one-subclass-out by head group —
were fitted. The independent/classical tier was refitted multi-seed so it carries
a seed spread of its own. Everything new is under `rebuilds\campaign26\`; nothing
in `baseline\` or `claude_overnight\best_models.py` was modified.

### What ran

| split | what it asks | units fitted |
|---|---|---|
| `cluster_out` fold 0 | predict a structural neighbourhood never seen (whole Butina clusters held out, cutoff 0.6, ECFP4 2048, 5 folds, no cluster split across folds) | graph tier 11 of 13; independent tier 4 of 13 |
| `loso` | predict a PFAS subclass never seen | graph tier 5 of 6 (PFCA x4, PFECA x1); independent tier 0 of 6 |
| `shipped` | job 2: the published split, now with spread on BOTH families | independent tier 9 of 13, x 6 seeds |

28 of the 51 feasible priority-1-to-3 units are fitted: independent tier 12 of
32, graph tier 16 of 19. Priorities 4 and 5 were not started, on instruction.
Of the 35 priority-1-to-3 instances the queue lists, 3 are impossible rather
than unfinished: `thyroid_in_vitro__shipped` (train = 29, below the tier's
threshold) and both `atmospheric_oh_rate` instances (Zenodo deposit not
downloaded).

Seeds 42, 43, 44 selected on; 47, 48, 49 held back and never selected on. Arms
are the baseline's own: plain `gnn` as control plus that endpoint's best arm from
`results\GNN_ALL.csv`, and the full `best_models.model_zoo` plus its NNLS blend.

`thyroid_in_vitro` is absent from both hard splits by design: its largest Butina
cluster is 41% of its 39 molecules, so a cluster-out fold is either most of the
dataset or nothing, and it has no feasible family holdout. `atmospheric_oh_rate`
is still blocked on the Zenodo download.

### Headline 1 — on BOTH hard splits, nothing beats the plain-`gnn` control

Cluster-out, 11 endpoints, fluorinated tier and all tier alike: **zero arms clear
the control's seed spread.** Plain `gnn` is itself the best arm on 7 of 11
endpoints; on the other 4 the best arm's margin sits inside the spread. The four
near-misses, fluorinated tier, RMSE mean ± sd over seeds 42-44:

| endpoint | best arm | best | control `gnn` | verdict |
|---|---|---|---|---|
| fraction_unbound | gnn+bde+pre(bde) | 0.4838 ± 0.0207 | 0.5092 ± 0.0150 | inside spread |
| hlm_clearance | gnn+pre(patents) | 0.4877 ± 0.0228 | 0.4887 ± 0.0207 | inside spread |
| water_solubility | gnn+bde+pre(patents_bde) | 1.0855 ± 0.0840 | 1.1629 ± 0.0420 | inside spread |
| radiative_efficiency | gnn+bdescalars | 0.0806 ± 0.0100 | 0.0898 ± 0.0070 | inside spread |

LOSO, 5 family holdouts: 2 `worse-or-equal`, 3 `inside spread`, **zero wins.**

This is the round-25 finding surviving a harder test. It is a negative result and
it is the useful kind: the control is the model to beat, and no feature block or
pretrained encoder beats it once the test set stops containing near-copies of
training molecules.

### Headline 2 — which PFAS families the model generalises to, per family

Averaging across families would hide this. Per held-out family, graph tier, best
arm, select seeds (`LOSO_TABLE_alltier.csv`):

| endpoint | held out | n | MAE | MAE/IQR | R2 | holdout IQR vs full IQR | reads as |
|---|---|---|---|---|---|---|---|
| boiling_point | PFCA | 10 | 12.08 degC | 0.187 | 0.90 | 64.8 / 112.0 | generalises |
| boiling_point | PFECA | 11 | 11.91 degC | 0.297 | 0.94 | 40.1 / 112.0 | generalises, but sd 2.16 is large |
| vapour_pressure | PFCA | 10 | 1.245 log10 mmHg | 0.440 | 0.42 | 2.83 / 5.71 | fails — error >1 order of magnitude |
| water_solubility | PFCA | 15 | 1.541 log10 mol/L | 0.533 | **-0.09** | 2.89 / 2.96 | fails |
| melting_point | PFCA | 20 | 55.64 degC | 0.614 | **-0.60** | 90.6 / 135.5 | fails |

So: **boiling point transfers to an unseen perfluoroalkyl family; melting point,
water solubility and vapour pressure do not.** On the three that fail, the model
is at or worse than predicting the holdout's own centre. Read MAE/IQR, not R2 —
a family's property range is narrower than the dataset's, which is what drives R2
negative, and the IQR columns show by how much.

The held-back seeds agree: boiling_point/PFCA MAE/IQR 0.172 on 47-49 against
0.187 on 42-44; melting_point/PFCA 0.625 against 0.614. The one disagreement is
boiling_point/PFECA, 0.401 held-back against 0.297 select, consistent with that
unit's large seed sd.

### Headline 3 — job 2 corrects the published baseline table on 4 of 9 endpoints

`baseline\BASELINE_TABLE.csv` gave the graph rows a seed sd and the classical
rows a single fit at seed 0. With both families carrying spread, four endpoints
the table records as a win become **ties inside the spread**
(`JOB2_MULTISEED_TABLE.csv`, fluorinated tier, leak-free track):

| endpoint | classical best | graph best | gap | gap / pooled sd | was | now |
|---|---|---|---|---|---|---|
| fraction_unbound | 0.4776 ± 0.0044 | 0.4743 ± 0.0291 | 0.0033 (0.69%) | 0.11 | independent | **tie** |
| hlm_clearance | 0.4946 ± 0.0012 | 0.4865 ± 0.0089 | 0.0081 (1.64%) | 0.91 | GNN | **tie** |
| mdr1_efflux | 0.4748 ± 0.0104 | 0.4867 ± 0.0154 | 0.0119 (2.45%) | 0.64 | independent | **tie** |
| ppb_human | 0.4160 ± 0.0054 | 0.4200 ± 0.0083 | 0.0040 (0.95%) | 0.40 | independent | **tie** |

The five that survive: `radiative_efficiency` (GNN, 30.8%, 6.8 sd),
`rlm_clearance` (GNN, 10.7%, 4.6 sd), `solubility_ph68` (GNN, 8.1%, 2.2 sd),
`ppb_rat` (classical, 10.7%, 1.9 sd), `vapour_pressure` (classical, 6.9%, 1.3 sd).
So of the 9 endpoints scored so far the split is 3 graph / 2 classical, not
4 classical — the "4 of 5 go to the classical tier" reading of the old table was
partly an artefact of the classical tier having no error bars. Four endpoints are
not yet refitted (boiling_point, melting_point, water_solubility,
acute_oral_ld50) so the 5-of-14 headline is not yet fully restated.

### Two defects found and fixed

1. **`lib/protocol.py`'s FTS pattern matched any alkanesulfonic acid** — no CF2
   required anywhere, and FTS is tested first, so CHES buffer, taurine,
   ethanesulfonic acid and a cyanine dye were all labelled FTS. Of the 39
   molecules the old pattern called FTS in this pooled data, **every one contains
   zero fluorine**. Fixed to anchor on the perfluorinated carbon, which is what
   an n:2 fluorotelomer sulfonate (Rf-CH2-CH2-SO3H) has. No FTS holdout was ever
   fitted, and with the fixed classifier **no endpoint has a feasible FTS holdout
   at all** — there are no genuine fluorotelomer sulfonates in these datasets.
   `campaign26\feasibility26.py` recomputes feasibility from the live classifier
   and rejects any "PFAS subclass" with a non-fluorinated member;
   `campaign26\CAMPAIGN26_FEASIBILITY.csv` supersedes
   `baseline\SPLIT_FEASIBILITY.csv` for this purpose. The `headgroup` column in
   `main_table.csv` was not used anywhere in this campaign.
2. **`aggregate26._verdict` called any positive gap a win when both sides had
   sd 0 or NaN** — the pooled sd went NaN, both criteria evaluated to +infinity,
   and a gap of 1e-9 passed. It fired once, on a one-seed smoke-test row; that
   output was deleted and the unit refitted at six seeds. A one-seed arm now
   reports sd NaN rather than 0.0, so unknown spread does not read as measured
   zero variance.

### What I am NOT claiming

- **Not** that the DFT or BDE features are useless on these splits — only that
  no arm's margin over the plain-`gnn` control exceeds the seed spread. With 3
  select seeds the spread is coarse, and a coarse spread is easy to hide inside.
- **Not** a full campaign. 28 of 51 feasible priority-1-to-3 units are fitted.
  The independent tier reached only 4 of 13 cluster-out units and **none** of the
  6 LOSO units, so "graph vs classical under a family holdout" is **not
  answered** — every LOSO number here is a graph-tier-versus-its-own-control
  statement. Priorities 4 and 5 (the `fluorinated_other` holdouts, cluster-out
  folds 1-4) were not started.
- **Not** a restatement of the 5-of-14 headline. Four endpoints are missing from
  job 2.
- **Not** a result about PFAS as a class. The family holdouts are n = 10-20. Four
  of the five are PFCA; one is PFECA. Nothing was held out for PFSA, FOSA, FTOH
  or FTS, so three of the six subclasses in the classifier are untested and the
  fourth does not exist in this data.
- **Not** partition-variance-aware for cluster-out. Only fold 0 of 5 was fitted,
  so the cluster-out numbers carry model-seed spread but no partition spread.
- **Not** a claim that `claude_blend`'s spread is complete. Its NNLS weights are
  fitted once and held fixed across seeds, so its sd is a lower bound. The
  per-model arms are unaffected.
- **Not** a tuning result. No hyperparameter was touched; `FIXED_XGB_PARAMS` were
  left alone, as cell 32's 40-trial Optuna study says they should be.
- **Not** peeked at. Nothing was selected on the held-back seeds 47-49, and no
  test set was used for model selection at any point.

### Files

New, all under `rebuilds\campaign26\`:

- `lib26.py` — the two splits, MAE/IQR scoring, aggregation, seed-group bookkeeping
- `feasibility26.py`, `CAMPAIGN26_FEASIBILITY.csv`, `feasibility26.log` — family feasibility from the fixed classifier
- `verify_split.py`, `SPLIT_CHECK.csv`, `verify_split.log` — proof that the fast Butina partition equals `protocol.butina_clusters`, plus per-unit sizes, leakage and IQRs
- `run_classical.py` — independent tier, multi-seed, on all three splits
- `run_gnn.py` — graph tier on the hard splits
- `queue26.ps1`, `relaunch_gnn.ps1`, `logs\` — launchers and run logs
- `aggregate26.py`, `show_tables.py` — the tables and `TABLES.txt`
- `CAMPAIGN26_ALL.csv`, `CAMPAIGN26_AGG.csv` — every per-seed row; the audit trail
- `CLUSTEROUT_TABLE.csv`, `CLUSTEROUT_TABLE_alltier.csv`
- `LOSO_TABLE.csv`, `LOSO_TABLE_alltier.csv`
- `JOB2_MULTISEED_TABLE.csv`
- `results\*__classical.csv`, `results\*__gnn.csv` — per arm per seed
- `results\*_preds.npz` — per-compound predictions per seed, with leak flag, head group and applicability-domain similarity
- `PROVENANCE.md` — which file each headline number comes from, and the decision rule

Modified elsewhere:

- `gpu_watchdog.ps1` — `$pats` extended with `run_gnn.py`, `run_classical.py`, `queue26.ps1` so campaign 26's workers are suspended with the rest when a generation needs the card
- `claude_overnight\build_notebooks.py` — new section 13, "Campaign 26", reading the campaign tables; the old section 13 verdict is now section 14

### To finish it

```
cd C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds
powershell -ExecutionPolicy Bypass -File campaign26\queue26.ps1 -Workers 2 -Threads 4
python campaign26\aggregate26.py
```

Resumable: every unit skips itself if its CSV exists. Remaining at priority <= 3
is 9 units, dominated by the four giants (`boiling_point`, `melting_point`,
`water_solubility`, `acute_oral_ld50`) whose independent-tier fits are an order of
magnitude dearer than the rest. The single highest-value missing piece is the
**independent tier on the LOSO splits** — without it the family-holdout result is
a graph-tier-only statement.

#### Addendum, same session (later units)

`solubility_ph68__cluster_out__fold0` finished on the independent tier after the
section above was written (6,770 s for that one unit), taking the independent
tier to 5 of 13 cluster-out units. It does not change headline 1: the graph
tier's best arm there, `gnn+pre(patents)` at 0.5706 +/- 0.0112, is still inside
the control's spread (`gnn` 0.5724 +/- 0.0043).

It does add a fourth graph-vs-classical comparison on cluster-out. Where both
tiers exist, all-compound tier, the classical side wins 3 and ties 1:

| endpoint | classical best | graph best | gap | gap / pooled sd | winner |
|---|---|---|---|---|---|
| ppb_human | claude_blend 0.4861 +/- 0.0053 | gnn+bde 0.4912 +/- 0.0103 | 1.05% | 0.44 | tie |
| solubility_ph68 | claude_hgb 0.5537 +/- 0.0051 | gnn+pre(patents) 0.5706 +/- 0.0112 | 2.98% | 1.38 | classical |
| ppb_rat | claude_blend 0.5487 +/- 0.0080 | gnn 0.6063 +/- 0.0187 | 9.50% | 2.83 | classical |
| radiative_efficiency | claude_rf 0.0468 +/- 0.0010 | gnn+bdescalars 0.0534 +/- 0.0057 | 12.46% | 1.15 | classical |

n = 4 endpoints. That is not enough to generalise from, and three of the four are
the smallest endpoints in the set, so this is flagged as a direction to finish,
not a finding.
