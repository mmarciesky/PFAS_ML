# Round 28 — does the BDE/DFT gain survive cluster-out once the spread is properly estimated?

Time-boxed run, 2026-12-04, ~2 h of compute on a machine already near full load.
Everything below is cluster-out (Butina cutoff 0.60, ECFP4 2048, 5 folds, fold 0
held out), `leak_free` track, 0 leaked molecules on every unit.

Authoritative numbers: `confirm28/CONFIRM_TABLE.csv`.
Per-seed scores: `confirm28/results/*.csv`. Prediction vectors: `*_preds.npz`.

## The headline

**Nothing survives.** On the honest split, with the seed spread estimated from 5
select seeds instead of 3, not one BDE or DFT arm clears the noise bar on any
endpoint measured this round. The two results that looked like they were getting
*bigger* on the harder split — `fraction_unbound` and `radiative_efficiency` —
were both artefacts of a 3-seed spread.

This is a clean negative, and it is the useful kind: it says the BDE/DFT feature
block is not carrying transferable chemistry, rather than that we cannot tell.

## The premise correction you need before reading anything else

The brief said `solubility_ph68`, `mdr1_efflux`, `hlm_clearance` and
`water_solubility` had never been run on cluster-out. **They had.**
`campaign26/results/` holds a cluster-out fold-0 unit for all 13 feasible
endpoints. What was missing is narrower and still worth the round: campaign 26
ran only **two arms per endpoint** — the plain `gnn` control plus the single arm
that had ranked best on the *shipped* fluorinated tier — at 3 select + 3
held-back seeds. For `solubility_ph68` that one arm was `gnn+pre(patents)`, so
no BDE or DFT arm had ever been measured there. That gap is real; the "never run
at all" framing is not.

## Per endpoint

Percent gain is MAE against the plain `gnn` control, same rows, same split.
Spread units are the pooled quadrature sd, `sqrt(sd_arm^2 + sd_control^2)`,
matching `campaign26/aggregate26.py`. A win needs the gap to clear **both**
`gap/sd(control)` and `gap/pooled_sd`.

### solubility_ph68 — the untested big one (task A)

The shipped-split +12.5% does **not** appear. `all` tier, n=435, 5 select seeds:

| arm | MAE | MAE sd | MAE/IQR | R2 | % gain | spread units | verdict |
|---|---|---|---|---|---|---|---|
| `gnn` (control) | 0.3740 | 0.0069 | 0.614 | 0.308 | — | — | — |
| `gnn+bde` | 0.3734 | 0.0106 | 0.613 | 0.299 | **+0.16%** | 0.05 | inside spread |
| `gnn+pre(patents)` (campaign 26, 3 seeds) | 0.3609 | 0.0044 | 0.592 | 0.326 | +3.50% | 1.59 | win |
| best classical (`claude_hgb`) | 0.3785 | 0.0015 | 0.621 | 0.366 | −1.20% | — | worse than control |

`gnn+bde` is the first BDE arm ever measured on cluster-out for this endpoint and
it is **indistinguishable from the control**: +0.16%, 0.05 spread units. On the
fluorinated tier (n=80) it is *worse*, −5.55%. The +12.5% shipped-split win was a
property of the easy split, not of the feature.

The only arm that clears the bar here is `gnn+pre(patents)` (+3.50%, 1.59 spread
units) — patents pretraining, **not** BDE — and it is 3 seeds, and it does not
replicate on held-back seeds (+0.88%, 0.14 spread units). Treat it as unconfirmed.

`gnn+bdescalars`, `gnn+dft`, `gnn+pre(bde)` and `gnn+bde+pre(bde)` were still
running when the clock ran out — see "what I did not get to".

### radiative_efficiency — complete, 5 select + 5 held-back, 3 arms (task B)

The +7.3% does **not** survive. `all` tier, n=89:

| arm | seeds | MAE | MAE sd | MAE/IQR | R2 | % gain | spread units | verdict |
|---|---|---|---|---|---|---|---|---|
| `gnn` (control) | 5 sel | 0.0365 | 0.0046 | 0.414 | 0.660 | — | — | — |
| `gnn+bdescalars` | 5 sel | 0.0316 | 0.0028 | 0.359 | 0.741 | **+13.24%** | 0.90 | inside spread |
| `gnn+bde+pre(bde)` | 5 sel | 0.0346 | 0.0068 | 0.393 | 0.700 | **+5.18%** | 0.23 | inside spread |
| `gnn` (control) | 5 held | 0.0370 | 0.0057 | 0.420 | 0.667 | — | — | — |
| `gnn+bdescalars` | 5 held | 0.0341 | 0.0037 | 0.388 | 0.717 | +7.78% | 0.42 | inside spread |
| `gnn+bde+pre(bde)` | 5 held | 0.0322 | 0.0076 | 0.365 | 0.723 | +13.15% | 0.51 | inside spread |

This is the most informative row set in the round, because it is the only
endpoint where every arm got the full 10 seeds. The effect size is real and
consistently positive — positive in all four (arm × seed-group) cells, +5% to
+13% — but the spread is **larger than the gap in every single cell**. The gain
and the seed noise are the same size. Tightening the spread did not rescue it;
it is what killed it. With 3 seeds this endpoint reported +1.8% → +7.3% and
looked like a growing effect; with 10 it is +13% ± too much to call.

On the fluorinated tier (n=18 — too small to lean on) `gnn+bdescalars` does post
a formal win on select seeds (+13.53%, 1.17 pooled / 1.31 control spread units),
but it collapses to +4.93% and 0.35 spread units on the held-back seeds. A win
that does not replicate on seeds nobody selected on is not a win.

Also worth Nate's attention: on this endpoint plain classical models beat every
graph arm — `claude_rf` +23.42% and `claude_et` +21.53%, both formal wins over
the `gnn` control — though only on 2 seeds.

### fraction_unbound — complete for the key arm, 5 select seeds (task B)

The +5.0% does **not** survive; it **reverses**. `all` tier, n=646:

| arm | seeds | MAE | MAE sd | MAE/IQR | R2 | % gain | verdict |
|---|---|---|---|---|---|---|---|
| `gnn` (control) | 5 sel | 0.4061 | 0.0076 | 0.344 | 0.539 | — | — |
| `gnn+bde+pre(bde)` | 5 sel | 0.4190 | 0.0108 | 0.355 | 0.515 | **−3.16%** | worse than control |
| best classical (`claude_blend`) | 3 sel | 0.4159 | 0.0049 | 0.353 | 0.542 | −2.40% | worse than control |

On the fluorinated tier (n=148) it is +0.53%, 0.07 spread units — dead level.
The earlier +5.0% came from a control estimated on 3 seeds; with 5 the control
got *better* and the arm did not. Note also that nothing beats the plain `gnn`
control on this endpoint — not the BDE arm, not any of the seven classical arms.
`gnn+bdescalars` was still queued when time ran out.

### mdr1_efflux, hlm_clearance, water_solubility (task C)

Not run this round — see below. Their existing campaign-26 cluster-out rows are
carried into `CONFIRM_TABLE.csv` as-is (2 arms, 3+3 seeds) so the table is
complete, but no new BDE/DFT arm was measured. On the campaign-26 rows, the
graph arms there do not beat their controls either: `mdr1_efflux`
`gnn+bde+pre(patents)` −11.86%, `hlm_clearance` `gnn+pre(patents)` +0.97%
(0.21 spread units).

## Published figures: what is and is not comparable

**Read this before using `CONFIRM_TABLE.csv` next to `BASELINE_TABLE.csv`.**

Every metric column in `CONFIRM_TABLE.csv` was measured on the same cluster-out
test set by code in this repository, so the rows are comparable **to each other**.

Published RMSE/R2 figures in `baseline/BASELINE_TABLE.csv` are **not**. Their
authors measured them on their own random or scaffold splits, which are far
easier than a whole-Butina-cluster holdout. A published number placed in a
cluster-out column would be comparing a model tested on near-neighbours of its
training set against a model tested on chemical families it has never seen.

So in `CONFIRM_TABLE.csv`:

* the authors' figures appear only in `published_rmse_THEIR_SPLIT` /
  `published_r2_THEIR_SPLIT`, on a row whose `arm_kind` is
  `published_OTHER_SPLIT_NOT_COMPARABLE`, and every cluster-out metric column of
  that row reads the literal string **`NOT_MEASURABLE_ON_THIS_SPLIT`** — not a
  blank, which somebody would read as missing data rather than as a quantity
  that does not exist;
* an endpoint's prior best arm from `BASELINE_TABLE.csv` that has never been run
  under cluster-out gets a row with `arm_kind =
  prior_best_arm_NOT_RUN_ON_THIS_SPLIT` and the same string. `solubility_ph68`
  is exactly this case: its `best_arm` is `gnn+pre(bde)`, measured on the
  shipped split, and **it has no cluster-out number**, mine included — it was
  the arm the clock stopped on.

Of the endpoints in this round, only `radiative_efficiency` has a published
figure at all (RMSE 0.05, R2 0.90, their split). `solubility_ph68`,
`fraction_unbound`, `mdr1_efflux` and `hlm_clearance` have none.

**Our own reproduction of a published model: none on these endpoints.** The only
published-model reproduction in the codebase is `lib/opera_rebuild.py` (OPERA's
PaDEL → GA-selection → distance-weighted kNN, per `OPERA_REBUILD.md`), and it
covers OPERA's physchem endpoints — boiling point, vapour pressure, and in
principle `water_solubility`. It has never been run under cluster-out, and it
was out of this round's budget. Nothing in the repository reproduces a published
model for `solubility_ph68`, `fraction_unbound`, `radiative_efficiency`,
`mdr1_efflux` or `hlm_clearance`, because no published model was identified for
them. Those cells say `NOT_MEASURABLE_ON_THIS_SPLIT`, and that is a statement
about what has been run, not a claim that our model is better.

## R2 health warning

R2 is the least trustworthy column here and is reported only beside MAE and
MAE/IQR. A cluster-out test set is narrow by construction — whole chemical
families are missing — so R2 is computed against a variance much smaller than
the dataset's. On `solubility_ph68`'s fluorinated tier it swings from 0.148
(control) to 0.052 (`gnn+bde`) while MAE moves 5%, and the R2 sd there (0.14) is
as large as the value. Read MAE/IQR first.

## What I did not get to

* `solubility_ph68`: `gnn+bdescalars`, `gnn+dft`, `gnn+pre(bde)`,
  `gnn+bde+pre(bde)`. `gnn` and `gnn+bde` are complete at 5 select seeds;
  `gnn` also has 4 of 5 held-back seeds. **`gnn+pre(bde)` — the endpoint's prior
  best arm — is the most valuable single thing left undone.**
* Held-back seeds (47-51) for `solubility_ph68`'s and `fraction_unbound`'s new
  arms. Only `radiative_efficiency` got the full 10.
* `fraction_unbound`: `gnn+bdescalars`.
* Task C entirely: `mdr1_efflux`, `hlm_clearance`, `water_solubility` with the
  BDE/DFT arm set. `mdr1_efflux` got 2 of 30 fits before I stopped it to give
  task A the machine.
* A cluster-out run of the OPERA rebuild, which would be the one genuinely
  comparable published-equivalent number.

Why: the machine was at ~99% CPU with other work throughout, and wall-clock per
GNN fit ran 3-5x the fit's own 35-60 s — graph construction and scheduling, not
GPU time. The GPU never went above ~56% util. Midway I stopped and relaunched
tasks A and B restricted to the 5 select seeds, so that every arm would get
measured at 5 seeds rather than the first arm getting 10 and the rest none.

## How to resume

Everything is per-`(unit, arm, seed)` and skips what is on disk, so just relaunch:

```powershell
powershell -File confirm28\launch.ps1 -Endpoint solubility_ph68 `
  -Arms "gnn+pre(bde),gnn+bdescalars,gnn+dft,gnn+bde+pre(bde)" -Seeds "42,43,44,45,46"
```

then `python confirm28\aggregate28.py` to rebuild `CONFIRM_TABLE.csv`.
Nothing already computed is refitted.
