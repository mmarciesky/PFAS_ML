# Audit27 STATUS — complete pass finished 2026-12-04 ~01:30

See AUDIT.md for the full report. Nothing outside audit27\ was written.
No process was killed.

## Done
- [x] Re-derived JOB2_MULTISEED_TABLE.csv from raw per-seed CSVs (0.00e+00 diff)
- [x] Re-derived it a SECOND time from raw prediction vectors (0.00e+00 diff)
- [x] Re-derived LOSO_TABLE_alltier.csv (exact)
- [x] Re-derived the 5 cluster-out units now on disk (table itself is stale)
- [x] Split integrity, 19 units: exact SMILES / canonical SMILES / InChIKey
- [x] Cluster-out holds whole Butina clusters (0 split across, 5/5 units)
- [x] LOSO holds whole head groups (5/5 units, train contains 0 members)
- [x] Held-back seeds 47-49 not selected on (positive evidence, 9/9)
- [x] Like-for-like row check, both sides of all 9 JOB2 rows
- [x] Paired bootstrap over test molecules vs the seed-spread yardstick
- [x] headgroup column: neither agent used it (content search, all .py)
- [x] SMARTS classifier spot-check, 23 structures
- [x] LEAKAGE_CENSUS.csv verified from raw data, 4 endpoints
- [x] search27 split provenance / like-for-like rows
- [x] pm7_proof headline arithmetic and caveats

## Findings (detail in AUDIT.md)
- F-1 DISCREPANCY, serious: the FTS SMARTS requires no fluorine. 39/39
  molecules labelled FTS across 4 endpoints contain ZERO fluorine. Two
  queued LOSO units would be published as PFAS-subclass holdouts with no PFAS.
- F-2 OVERCLAIM: "win" tested against seed spread only; test-set spread is
  1.1-3.2x larger. Only 1 of 5 claimed wins survives a paired bootstrap.
- F-3 OVERCLAIM (code bug): _verdict returns "win" for any positive gap when
  BOTH sides have sd 0 or NaN. Already firing on the one cluster-out row.
- F-4 ASYMMETRY: GNN side of JOB2 selected over all its seeds with no
  held-back check; blend weights frozen across seeds, understating classical sd.
- F-5 STALENESS (not a fault): CLUSTEROUT_TABLE_alltier.csv is 4 rows behind
  results\; aggregate26.py will fix it on its next pass.
- F-6 DISCREPANCY in the published baseline: thyroid_in_vitro reported at
  n=20 test but today's code yields n=10. Not reproducible.

## Not done
- search27 has produced no numerical results yet (preflight only).
  Its numerical audit still needs doing.
- CLUSTEROUT_TABLE.csv / LOSO_TABLE.csv (fluorinated-tier variants).
- Magnitude (not direction) of the frozen-blend-weight sd bias.

## Files
a1_rederive_job2.py          A1_job2_classical_recheck.csv, A1_job2_gnn_recheck.csv
a2_overclaim.py              A2_seed_asymmetry.csv
a3_bootstrap.py              A3_bootstrap_job2.csv   <- WRONG STATISTIC, kept for the record
a3b_bootstrap_fixed.py       A3b_bootstrap_job2_fixed.csv  <- the correct one
a4_headgroup.py              A4_headgroup_vs_protocol.csv, A4_classifier_spotcheck.csv
a5_splits.py                 A5_split_integrity.csv, A5_fts_contamination.csv
a6_search27_and_census.py    A6_leakage_census_recheck.csv, A6_search27_rowcheck.csv
a7_rest.py                   A7_heldback_independence.csv, A7_my_*_TABLE_alltier.csv
a8_verdict_bug.py            (prints only)
probe_load.py                (diagnostic: data dirs come from importing gnn_run)
