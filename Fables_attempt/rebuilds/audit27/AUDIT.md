# audit27 — independent audit of campaign26, search27, baseline and pm7_proof

Auditor: independent agent. Date: 2026-12-04, ~01:30.
Nothing outside `audit27\` was written or modified. No process was killed.
Every script below is in this folder and re-runnable.

**Headline.** The arithmetic is clean. I re-derived every headline number in
`JOB2_MULTISEED_TABLE.csv` and `LOSO_TABLE_alltier.csv` from the raw per-seed
CSVs *and* independently from the saved prediction vectors, and got exact
agreement to the last printed digit — 0.00e+00 maximum absolute difference, on
every column I checked. Split integrity is sound. The leakage census is
correct. Neither agent touched the broken `headgroup` column.

Two findings do matter, and one of them is decisive:

1. **The `FTS` head-group class contains no fluorine whatsoever** (F-1 below).
   Two queued leave-one-subclass-out units would be presented as PFAS-subclass
   holdouts while actually holding out buffer salts and dyes. Prospective —
   catch it before it is written up.
2. **"Win" is measured against seed spread only.** Test-set sampling noise on
   these 48–151-molecule subsets is 1.1–3.2x larger. Only 1 of the 5 claimed
   wins survives a paired bootstrap over test molecules (F-2).

Nothing I found makes me think a number was fabricated or a split was fudged.

---

## CONFIRMED CORRECT

### C-1. `JOB2_MULTISEED_TABLE.csv` reproduces exactly — twice over
**Checked:** all 9 endpoints x {rmse, rmse_sd, mae, mae_iqr, r2, seeds,
rmse_heldback, rmse_heldback_sd, chosen arm}, classical and GNN sides.
**How:** `a1_rederive_job2.py` re-concatenates `campaign26\results\*.csv`,
reselects the best arm on seeds 42–44 only, and re-aggregates with plain pandas
— no project code. Then `a3b_bootstrap_fixed.py` recomputes RMSE a second time
straight from the per-seed prediction vectors in the `_preds.npz` files.
**Found:** maximum absolute difference **0.00e+00** on every column, both
routes. Best-arm and seed-count agreement 9/9. The 4-of-9 "flip from win to
tie" claim is arithmetically correct: exactly 4 rows (`fraction_unbound`,
`hlm_clearance`, `mdr1_efflux`, `ppb_human`) carry `verdict_now = inside
spread` and `contradicts_baseline = True`, and each one's
`gap_vs_pooled_sd` (0.11, 0.90, 0.64, 0.40) is genuinely below 1.0. I
recomputed `gap_vs_pooled_sd` by hand for three rows and it matches to 2 d.p.
**Confidence: high.**

### C-2. Competing arms were scored on identical rows
**Checked:** the like-for-like requirement, on both sides of every JOB2 row.
**How:** `a3_bootstrap.py` / `a3b` compare the SMILES arrays in the
campaign26 classical `_preds.npz` against the baseline GNN `_preds.npz`,
element by element, and recompute the fluorinated+leak-free mask independently
on each file from `evaluate.n_fluorine`.
**Found:** same length, same order, same set, identical `obs`, for all 9
endpoints. `n_classical == n_gnn` on all 9 (151/113/97/112/48/52/113/68/50).
No arm saw more molecules than its competitor. **Confidence: high.**

### C-3. Split integrity — no train/test overlap anywhere it matters
**Checked:** all 19 campaign26 units that have results, by exact SMILES, RDKit
canonical SMILES, and InChIKey. **How:** `a5_splits.py` rebuilds each split
with `lib26.build_split` and intersects the three key sets.
**Found:** zero overlap on every cluster-out and every LOSO unit, by all three
keys. The only overlaps are on the authors' *shipped* splits — `mdr1_efflux` 1,
`ppb_human` 3, `ppb_rat` 5 — which are the known upstream leaks, match
`SPLIT_CHECK.csv` and `LEAKAGE_CENSUS.csv` exactly, and are removed by the
`leak_free` track that every reported number uses. **Confidence: high.**

### C-4. Cluster-out really holds out whole Butina clusters
**Checked:** all 5 cluster-out units with results. **How:** loaded the cached
Butina partition and counted cluster ids appearing on both sides.
**Found:** `clusters_split_across = 0` on all 5. Not one cluster is divided.
**Confidence: high.**

### C-5. LOSO really holds out an entire head group
**Checked:** all 5 LOSO units with results. **How:** compared
`head_group` labels across train and test.
**Found:** test set is 100% the target family; train contains **0** members of
it; and the test set is the *entire* family (`n_test ==
family_members_total`) in all 5 cases. Structurally this is exactly what was
claimed. (See F-1 for whether the *label* means what it says.)
**Confidence: high.**

### C-6. Held-back seeds were genuinely not selected on
**Checked:** whether seeds 47–49 influenced arm choice. **How:**
`a7_rest.py` recomputes the argmin arm separately on the select seeds and on
the held-back seeds, and compares both to the arm the table actually chose.
**Found:** the chosen arm is the select-seed argmin on **9/9** endpoints, and
on **2/9** (`radiative_efficiency`, `solubility_ph68`) the held-back seeds would
have chosen a *different* arm. That disagreement is the positive signature of
honest holdout — had the held-back seeds leaked into selection, the chosen arm
would have been the argmin on both. Code path confirms it: `_pick()` filters
`seed_group == "select"` before sorting. **Confidence: high.**

### C-7. Neither agent used the broken `headgroup` column
**Checked:** every `.py` under `rebuilds\`. **How:** content search for
`headgroup`, `head_group`, `main_table`.
**Found:** `headgroup` and `main_table` appear **only** in
`ROUND25_PROGRESS_LOG.md` (prose). Both `campaign26\lib26.py:210` and
`search27\lib27.py:292` build their family labels from
`protocol.family_labels()`, i.e. the SMARTS classifier, as required. No code
reads `C:\Users\nateb\Documents\ML\Data\main_table.csv`.
I also confirmed the column *is* as bad as described: of 868 unique parent
molecules, 564 are labelled `Carboxylate`, and 397 of those have no recognised
head group at all under the SMARTS classifier, while a further 96 are actually
PFECA; 72 molecules labelled `Sulphonate` are PFECA. (Your note says 448 of
882 wrong; I get a similar magnitude from a slightly different parent
de-duplication — I did not try to reproduce the exact count.)
**Confidence: high that neither agent used it.**

### C-8. The SMARTS classifier is right on all six reference structures
**Checked:** PFOA, PFOS, GenX, 6:2 FTS, 8:2 FTOH, FOSA, plus 9 more.
**How:** `a4_headgroup.py` calls `protocol.head_group` directly.
**Found:** PFOA -> PFCA, PFOA anion -> PFCA, PFBA -> PFCA, PFHxA -> PFCA,
PFOS -> PFSA, PFBS -> PFSA, GenX -> PFECA, ADONA -> PFECA, HFPO-TA -> PFECA,
6:2 FTS -> FTS, 4:2 FTS -> FTS, 8:2 FTOH -> FTOH, 6:2 FTOH -> FTOH,
FOSA -> FOSA, N-EtFOSA -> FOSA. **15/15 correct.** The pattern-ordering logic
(PFECA before PFCA, FOSA before FTS) does the right thing on GenX in
particular. **Confidence: high.** But see F-1.

### C-9. `LEAKAGE_CENSUS.csv` is correct
**Checked:** the "8 of 14 clean" claim and the LD50 189 figure, plus two more.
**How:** `a6_search27_and_census.py` reloads each endpoint from raw source via
`datasets.load`, re-applies `best_models.ensure_split`, and recounts leaked
test records three ways from scratch.
**Found, exact matches on all four:**

| endpoint | exact | canonical | InChIKey | census says |
|---|---|---|---|---|
| acute_oral_ld50 | 155 | 186 | **189** | 155 / 186 / **189** |
| boiling_point | 0 | 0 | 0 | 0 / 0 / 0 |
| ppb_rat | 5 | 5 | 5 | 5 / 5 / 5 |
| melting_point | 16 | 19 | 19 | 16 / 19 / 19 |

Endpoints with `leak_ikey_records == 0`: **8 of 14** — boiling_point,
vapour_pressure, fraction_unbound, hlm_clearance, rlm_clearance,
solubility_ph68, thyroid_in_vitro, radiative_efficiency. Claim confirmed.
(The 15th endpoint, `atmospheric_oh_rate`, is absent because it needs the Zenodo
deposit; "8 of 14" is of the 14 censusable, which is stated.)
**Confidence: high.**

### C-10. `LOSO_TABLE_alltier.csv` reproduces exactly
**Checked:** all 5 rows, all metric columns. **How:** `a7_rest.py` re-derives
the table from raw rows independently.
**Found:** identical on every field including the sds (0.3785, 2.1579, 10.8798,
0.0775, 0.1667) and the negative R2 values. **Confidence: high.**

### C-11. No preprocessing leakage
**Checked:** whether imputation / variance filtering is fitted on test data.
`best_models.clean()` takes the train median and the train zero-variance mask
and applies both to test. Feature matrices are built per-molecule, so
featurising the whole pool once and indexing in (`run_classical.py:105`) does
not leak. **Confidence: high.**

### C-12. search27's test rows are like-for-like with the baseline
**Checked:** my own suspicion that `PREFLIGHT.csv` expecting *different*
feature-cache hashes for 4 endpoints meant search27 was scoring different rows.
**How:** `a6` calls `lib27.load_split` for all 14 endpoints and compares the
test SMILES list, in order, against the baseline's `_preds.npz`.
**Found: my suspicion was wrong.** search27's test rows are byte-identical, in
the same order, to the baseline's for **13 of 14** endpoints, and the hash it
computes matches `PREFLIGHT.csv` in all 14. The 4 `dft_test_cached = False`
entries simply mean the DFT block was never cached under *that* row list before
(`cache\` holds an older variant for those endpoints from an earlier round);
`warm_dft.py` computing them is correct behaviour, not a split change.
**Confidence: high.** The one exception is D-2 below.

### C-13. pm7_proof's headline arithmetic holds
**Checked:** `pm7_headline.json`'s six `ratio_noise_over_tolerance` values and
the "0.5–3.5 kcal/mol" sentence. All six ratios reproduce from the stated
noise and `tolerance_half` figures (14.51, 24.62, 2.08, 3.54, 7.24, 6.98 — all
consistent with unrounded inputs), and the 0.503 / 3.498 tolerances in the
VERDICT block match the tolerance table. The caveat list is unusually
complete and pre-empts the three objections I would have raised: the two sides
come from different populations, the DFT columns are surrogate predictions not
raw DFT, and the tolerance was measured where the features look their best
(against a rich descriptor baseline the DFT block was worth nothing). The
self-reported BDE reconstruction floor of 1.90 kcal/mol does not threaten the
conclusion: 7.29 - 1.90 is still 10x the 0.503 tolerance.
The `fluorination_verdict` is reported as a **negative** result and the
"worse for PFAS" argument was dropped — that is the right call on rho = -0.29.
**Confidence: medium-high** (I checked the arithmetic and the logic of the
claim, not the underlying quantum table).

---

## FINDINGS

### F-1. DISCREPANCY (serious, prospective) — the `FTS` class contains zero fluorine
The FTS SMARTS in `lib\protocol.py:207` is

    [CX4;!$([CX4](F))][CX4;!$([CX4](F))][SX4](=O)(=O)[OX1,OX2H1]

It requires two sp3 carbons *not* bearing fluorine, bonded to a sulfonate.
**It never requires any fluorine anywhere.** Every other pattern anchors on a
CF2; this one does not. So any ordinary alkanesulfonic acid with a two-carbon
chain to the sulfur is classified `FTS`, and because the patterns are tried in
order and FTS is tried before FTOH/PFECA/PFSA/PFCA, the label sticks.

Measured on the real pooled data (`a5_splits.py`):

| endpoint | n labelled FTS | with **zero** fluorine | example |
|---|---|---|---|
| melting_point | 16 | **16 (100%)** | `OS(=O)(=O)CCNC1CCCCC1` (CHES buffer) |
| acute_oral_ld50 | 19 | **19 (100%)** | a biphenyl propanesulfonate ester |
| water_solubility | 3 | **3 (100%)** | `NCCS(O)(=O)=O` (taurine) |
| vapour_pressure | 1 | **1 (100%)** | a cyanine dye disulfonate |

Not one molecule in any FTS group is a fluorotelomer sulfonate. Every other
family is clean: PFCA, PFSA, PFECA, FTOH, FOSA all show 0% zero-fluorine
across all five endpoints checked.

Why it matters now: `SPLIT_CHECK.csv` lists `melting_point__loso__FTS`
(n_test = 16) and `acute_oral_ld50__loso__FTS` (n_test = 19) as feasible,
queued units. Neither has results yet. If they complete and are reported as
written, two rows of the leave-one-subclass-out table will say "FTS held out"
while in fact holding out a buffer salt, taurine and a dye — and the headline
claim of that table is specifically *"a real PFAS subclass held out — the claim
Nate needs"* (`lib26.py` docstring). It would also be the only LOSO row for
`acute_oral_ld50`.

This is an upstream bug in `protocol.py`, not something either agent
introduced; `SPLIT_FEASIBILITY.csv` inherits it too. Nothing already in
`LOSO_TABLE_alltier.csv` is affected — those 5 rows are PFCA and PFECA.
**Fix:** add a fluorine anchor, e.g. require `[CX4](F)(F)` on the carbon
adjacent to the ethylene bridge. **Confidence: high — directly measured, 39 of
39 molecules.**

### F-2. OVERCLAIM — "win" is tested against seed noise, not sampling noise
The verdict rule is `gap > 1.0 x pooled seed sd` on both criteria. That asks
*"would a rerun at a different seed reverse this?"* It does not ask *"would a
different sample of PFAS molecules reverse this?"* — which is the question a
reader of the table will take it to answer. On subsets of 48–151 molecules the
second source of noise is the larger one.

I measured it. `a3b_bootstrap_fixed.py` runs a 4000-draw paired bootstrap over
test molecules, resampling the *same* molecules for both arms and recomputing
the **same statistic the table reports** (mean over seeds of per-seed RMSE — my
first attempt bootstrapped the RMSE of the seed-averaged prediction, which
silently ensembles the GNN seeds; that version is wrong and is kept only as
`a3_bootstrap.py` for the record).

| endpoint | n | table verdict | gap | seed sd | **bootstrap sd** | gap/seed sd | **gap/boot sd** | 95% CI | p |
|---|---|---|---|---|---|---|---|---|---|
| radiative_efficiency | 52 | **win** (GNN) | .0443 | .0065 | .0188 | 6.85 | **2.36** | [.011, .085] | **.003** |
| rlm_clearance | 113 | **win** (GNN) | .0569 | .0124 | .0333 | 4.58 | 1.71 | [-.005, .125] | .071 |
| solubility_ph68 | 68 | **win** (GNN) | .0523 | .0235 | .0433 | 2.23 | 1.21 | [-.032, .138] | .238 |
| ppb_rat | 48 | **win** (classical) | .0502 | .0271 | .0389 | 1.85 | 1.29 | [-.122, .031] | .221 |
| vapour_pressure | 50 | **win** (classical) | .0823 | .0622 | .0912 | 1.32 | 0.90 | [-.246, .104] | .390 |
| fraction_unbound | 151 | tie | .0033 | .0294 | .0149 | 0.11 | 0.22 | [-.026, .032] | .782 |
| hlm_clearance | 113 | tie | .0081 | .0090 | .0285 | 0.90 | 0.28 | [-.049, .065] | .751 |
| mdr1_efflux | 97 | tie | .0119 | .0186 | .0211 | 0.64 | 0.56 | [-.052, .030] | .583 |
| ppb_human | 112 | tie | .0040 | .0099 | .0258 | 0.40 | 0.16 | [-.055, .047] | .873 |

Test-set spread is **1.1x to 3.2x** the seed spread the table uses as its
yardstick. **Of the 5 "win" verdicts, only `radiative_efficiency` survives at
95%.** `rlm_clearance` is borderline (p = .07) and I would not call it dead.
`solubility_ph68`, `ppb_rat` and `vapour_pressure` are inside the noise:
`vapour_pressure`'s CI spans [-0.25, +0.10], i.e. the sign of the result is
not established.

Every "tie" verdict is also a tie under the bootstrap — the table is never
wrong in the conservative direction. And the "4 of 9 flip to tie" message is,
if anything, *understated*: on a test-set bootstrap it is 8 of 9.

**Recommendation:** keep the `gap_vs_pooled_sd` column, add a bootstrap column
beside it, and reserve the word "win" for rows that clear both. A single
sentence — *"the spread quoted is seed-to-seed only; on 50-molecule subsets
test-set resampling is 1.5–3x larger"* — would stop the table being read as
more than it is. **Confidence: high on the measurement; the call on wording is
a judgement.**

### F-3. OVERCLAIM (code bug) — `_verdict` grants a free "win" when *both* sides have no spread
`aggregate26.py`'s docstring promises: *"An arm with sd = 0 ... gets no free
pass: the pooled sd then falls back to the other arm's sd."* That fallback
covers only the case where **one** side has sd = 0. When **both** are 0 or NaN
— one seed each, or a deterministic arm against a one-seed arm — the list
`sds` is empty, `pooled` and `ctrl` are both NaN, so `a` and `b` are both
`+inf` and the verdict is `"win"` for *any* positive gap, however small.
Executed directly (`a8_verdict_bug.py`):

| case | gap | sd_win | sd_lose | verdict |
|---|---|---|---|---|
| both sides 1 seed | 1.09e-02 | 0.0 | 0.0 | **win** |
| tiny gap, both sd = 0 | 1e-09 | 0.0 | 0.0 | **win** |
| tiny gap, both sd = NaN | 1e-09 | NaN | NaN | **win** |
| normal | 1e-03 | .005 | .004 | inside spread |

**It is already firing.** The single row in `CLUSTEROUT_TABLE_alltier.csv`
(`radiative_efficiency fold0`) has `gnn_best_seeds = 1`, `gnn_best_rmse_sd =
0.0`, `control_gnn_rmse_sd = 0.0`, and gets `gnn_best_beats_control = "win"`
from two numbers that carry no reproducibility information at all. The
graph-vs-classical `winner` on that row happens to come out `tie` because the
classical side has 2 seeds and a real sd, so no headline is wrong *today* — but
the feature claim ("gnn+bdescalars beats plain gnn") on that row is unsupported
as written.
Related, cosmetic but misleading: a 1-seed arm is printed as `sd = 0.0`, which
reads as *measured zero variance* rather than *unknown*. It should be blank.
**Fix:** in `_verdict`, return `"inside spread"` (or a new `"no spread"`) when
`sds` is empty. **Confidence: high — reproduced by executing the function.**

### F-4. ASYMMETRY — the two sides of JOB2 are not selected the same way
Not an arithmetic error, and `job2_table`'s docstring is upfront that the GNN
side is read from `baseline\results\`. But three asymmetries compound, all in
the same direction (favouring the GNN side's headline number):

1. **Selection protocol.** The classical arm is chosen on seeds 42–44 and then
   re-reported on held-back 47–49 (`classical_rmse_heldback` is in the table).
   The GNN arm is chosen over **all** of its seeds — `best =
   ba.dropna(...).sort_values("rmse_mean").iloc[0]` — with **no select/held-back
   split and no held-back column at all**. The campaign's own rule #1 is not
   applied to the GNN side. Mitigating: only 3 GNN arms per endpoint were in
   scope, versus 7 classical arms, so the classical side faces more
   winner's-curse exposure from arm count.
2. **Different seeds.** Classical uses 42/43/44; GNN uses 0/1/2 (or 0–4). Not
   wrong — they are independent runs — but the sds are not drawn from a common
   pool, and `gnn_seeds` is 5 for 3 endpoints against 3 for the classical side.
3. **Within-endpoint mismatch on the control.** For `fraction_unbound`,
   `radiative_efficiency` and `vapour_pressure` the GNN best arm averages 5
   seeds while the plain-`gnn` control averages 3. The
   `gnn_best_beats_control` comparison there is a 5-seed mean against a 3-seed
   mean.

Also worth Nate knowing: **the blend weights are frozen.** For the shipped
split, `run_classical.py` reuses the blend weights from
`baseline\results\<key>_tiers.csv` (fitted once at seed 0) across all six
seeds. `claude_blend` is the selected arm on 6 of 9 endpoints. So
`classical_rmse_sd` captures base-model seed variation but **not**
weight-fitting variation, which makes it an underestimate — `ppb_rat`'s
`classical_rmse_sd = 0.0020` is implausibly tight for n = 48. A smaller
classical sd shrinks the pooled sd and therefore *inflates*
`gap_vs_pooled_sd`, pushing toward "win". This is the mechanism behind the
`ppb_rat` "classical win" at 1.85 that the bootstrap puts at p = 0.22.
The code records the weight source in a `blend_weights_source` column, so it is
auditable — but the sd column should carry a footnote.
**Confidence: high on the facts; medium on how much the frozen weights move the
sd, which I did not refit.**

### F-5. STALENESS, not a fault — `CLUSTEROUT_TABLE_alltier.csv` is 4 rows behind
The campaign26 tables were last written at **01:03:31**. Five result files have
landed since (01:06 to 01:26). `CLUSTEROUT_TABLE_alltier.csv` therefore holds
**1 row** where the results directory now supports **5**. This is the
"half-written, not an error" case and the agent's own `aggregate26.py` will fix
it on its next pass.

Flagging it only because the four pending rows change the picture, and I
re-derived them (`A7_my_CLUSTEROUT_TABLE_alltier.csv`):

| endpoint | n | gnn_best | gnn rmse | classical_best | cls rmse |
|---|---|---|---|---|---|
| mdr1_efflux | 529 | gnn (= control) | 0.4403 | *not run yet* | — |
| ppb_human | 362 | gnn+bde | 0.4912 | claude_blend | **0.4861** |
| ppb_rat | 177 | gnn (= control) | 0.6063 | claude_blend | **0.5487** |
| radiative_efficiency | 89 | gnn+bdescalars | 0.0467 | claude_rf | 0.0468 |
| solubility_ph68 | 435 | gnn+pre(patents) | 0.5706 | *not run yet* | — |

On the harder cluster-out split the classical tier is ahead on `ppb_rat` by
9.5% and on `ppb_human` by 1.0%, and on `mdr1_efflux` and `ppb_rat` no feature
arm beats plain `gnn` at all. Nobody is claiming otherwise — the table just
does not say it yet. Worth waiting for before presenting a cluster-out story.
**Confidence: high on the re-derivation; these are live files and will change.**

### F-6. DISCREPANCY in the *published baseline* — thyroid_in_vitro is not reproducible
Not campaign26's or search27's doing; neither uses this endpoint. But
`BASELINE_TABLE.csv` is the reference everything is measured against, so:

`BASELINE_TABLE.csv` reports `thyroid_in_vitro` at **n = 20** test molecules,
and `thyroid_in_vitro_baseline_preds.npz` indeed holds 20 unique test SMILES
(not 10 duplicated — I checked). But `SPLIT_CHECK.csv`, `LEAKAGE_CENSUS.csv`,
and `lib27.load_split` run today all produce **29 train / 10 test**. The
dataset has 39 usable rows; 20 test implies roughly a 50/50 split, whereas
`best_models.ensure_split` now applies `random 75/25, seed 0`. The split logic
or the source data changed since that row was produced.

Consequence: the `thyroid_in_vitro` row of the published baseline cannot be
regenerated with current code, and any comparison against it is not
like-for-like. Note also that `beats_control` is `False` and `published_rmse`
is NaN for that row, so little rests on it — but `baseline\make_thyroid_split.py`
and `thyroid_published.csv` exist and should say which split is canonical.
**Confidence: high that the two disagree; I did not determine which is right.**

---

## COULD NOT CHECK

- **search27 results.** As of 01:30 `search27\` contains only `lib27.py`,
  `stage1.py`, `probe27.py`, `warm_dft.py` and `results\PREFLIGHT.csv`. There
  is no arm-search output, no breadth-first table and no deep-confirmation
  table to re-derive. I audited what exists: the preflight row counts, the
  split provenance (C-12), and that `matrices()` fits `clean()` on train only
  and takes family labels from the SMARTS classifier (C-7). **The numerical
  audit of search27 has not been done and still needs doing.**
- **`CLUSTEROUT_TABLE.csv` / `LOSO_TABLE.csv`** (the `fluorinated`-tier
  variants) — not re-derived; I spent the budget on the `alltier` versions and
  JOB2, which carry the headline claims.
- **Whether the frozen blend weights materially understate the classical sd.**
  Answering it needs one refit of the OOF blend per seed, which I judged not
  worth the CPU while two campaigns are running. The direction of the bias is
  certain (F-4); the magnitude is not.
- **pm7_proof's underlying quantum table.** I checked the headline arithmetic
  and the caveats, not the 285-molecule PM7-vs-DFT pairing itself.
- **The exact "448 of 882" headgroup error count** — I reproduce the right
  order of magnitude from a different parent de-duplication (C-7), not the
  exact figure.

---

## OVERALL JUDGEMENT

**campaign26: safe to present, with two edits.**
I attacked the numbers from three independent directions — re-aggregating the
raw CSVs with no project code, recomputing RMSE from the raw prediction
vectors, and re-deriving the selection from scratch — and could not find an
arithmetic error. Splits are genuinely disjoint by three different molecular
keys; cluster-out holds whole clusters; LOSO holds whole families; the
held-back seeds were genuinely held back, and I have positive evidence for that
rather than just the absence of negative evidence. The code is candid about its
own limits to an unusual degree, and the "4 of 9 flip to tie" claim is correct
and conservatively stated.

The two edits before presenting: **(a)** say in the table that the spread is
seed-to-seed only, and either drop the word "win" for the four rows that fail a
test-set bootstrap or report the bootstrap beside it — `vapour_pressure` and
`ppb_rat` in particular should not be presented as classical wins; **(b)** fix
the `_verdict` both-sides-zero-spread path before any more single-seed rows
reach the tables.

**The FTS bug (F-1) must be fixed before the LOSO table is extended.** Two
units in the queue would otherwise be published as PFAS-subclass holdouts
containing no PFAS.

**search27: no verdict possible.** Nothing numerical has been produced yet.
Its data plumbing checks out, which is a good sign but is not a result.

**baseline: one row (thyroid_in_vitro) is not reproducible** and should carry a
caveat or be regenerated.

**pm7_proof: sound.** Arithmetic reproduces, the caveats pre-empt the
objections I would have raised, and the negative fluorination result is
reported as negative rather than buried.
