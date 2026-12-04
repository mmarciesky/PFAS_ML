## 2026-12-04 — round 28: cluster-out confirmation of the BDE/DFT arms (time-boxed, ~2 h)

Asked whether the BDE/DFT gains survive cluster-out once the seed spread is
estimated from 5 seeds rather than 3. Wrote only into `confirm28/`; reused
`campaign26/lib26.py` for the Butina partition, fold dealing, pooled loading and
`score26` scoring, and `baseline/run_baseline.parse_arm` for the arm grammar.
New code is `confirm28/run28.py` (same fit as `campaign26/run_gnn.py` but with
an explicit arm set and one CSV per `(unit, arm, seed)`, so a restart loses one
fit instead of a whole unit) and `confirm28/aggregate28.py`.

**Answer: nothing survives.** No BDE or DFT arm clears the noise bar on any
endpoint measured this round, on either seed group, on either tier.

- `solubility_ph68` (the untested big one): `gnn+bde` is the first BDE arm ever
  measured here under cluster-out — MAE 0.3734 ± 0.0106 vs control 0.3740 ±
  0.0069, **+0.16%, 0.05 spread units**; −5.55% on the fluorinated tier. The
  shipped-split +12.5% does not appear. `gnn+pre(patents)` (patents, not BDE,
  3 seeds) is the only arm clearing the bar (+3.50%, 1.59 spread units) and it
  does not replicate on held-back seeds (+0.88%, 0.14).
- `radiative_efficiency` (complete, 5 select + 5 held back, 3 arms): the +7.3%
  does not survive. `gnn+bdescalars` +13.24% select / +7.78% held back;
  `gnn+bde+pre(bde)` +5.18% / +13.15%. Positive in all four cells, but the
  pooled spread exceeds the gap in **every** cell (0.23-0.90 spread units).
  The effect size is real; the noise is the same size. Tightening the spread is
  what killed it, not what rescued it.
- `fraction_unbound`: the +5.0% **reverses**. `gnn+bde+pre(bde)` −3.16% (all
  tier), +0.53% / 0.07 spread units (fluorinated). The old gain came from a
  3-seed control; with 5 seeds the control improved and the arm did not. Nothing
  on this endpoint beats the plain `gnn` control, classical arms included.

**Premise correction:** cluster-out fold 0 had already been run for all 13
feasible endpoints, `solubility_ph68`, `mdr1_efflux`, `hlm_clearance` and
`water_solubility` included. What was missing was arms, not endpoints —
campaign 26 ran only the `gnn` control plus the single best *shipped-split* arm
per endpoint, which for `solubility_ph68` was `gnn+pre(patents)`, so no BDE/DFT
arm had ever been measured there.

**Comparability, stated so it cannot be misread:** published RMSE/R2 in
`baseline/BASELINE_TABLE.csv` were measured by their authors on their own easy
splits and are not movable onto cluster-out. In `confirm28/CONFIRM_TABLE.csv`
they sit only in `published_*_THEIR_SPLIT` columns on rows flagged
`published_OTHER_SPLIT_NOT_COMPARABLE`, and every cluster-out metric column of
such a row reads `NOT_MEASURABLE_ON_THIS_SPLIT` rather than being left blank.
No published-model reproduction exists in the codebase for any endpoint in this
round: `lib/opera_rebuild.py` covers OPERA's physchem endpoints only and has
never been run under cluster-out.

Not reached: `solubility_ph68`'s `gnn+pre(bde)` (its prior best arm — the most
valuable thing left), `gnn+bdescalars`, `gnn+dft`, `gnn+bde+pre(bde)`;
held-back seeds for the new `solubility_ph68` and `fraction_unbound` arms; task C
(`mdr1_efflux`, `hlm_clearance`, `water_solubility`) entirely; a cluster-out
OPERA rebuild. The machine was near 99% CPU throughout and wall-clock per GNN
fit ran 3-5x the fit's own 35-60 s, with GPU util never above ~56% — the limit
was graph construction and scheduling, not the GPU.

Deliverables: `confirm28/CONFIRM_TABLE.csv`, `confirm28/FINDINGS.md`,
per-seed scores and prediction vectors in `confirm28/results/`.
Resumable: every unit skips its own existing CSV.
