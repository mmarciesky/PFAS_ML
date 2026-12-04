"""Print the campaign 26 tables in a compact, quotable form. Read-only."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
pd.set_option("display.width", 300)
pd.set_option("display.max_columns", 100)


def fmt(v, nd=4):
    if v != v:
        return "n/a"
    return ("%%.%df" % nd) % v


def main():
    for fn, cols in [
        ("CLUSTEROUT_TABLE.csv",
         ["endpoint", "n", "obs_iqr", "gnn_best", "gnn_best_rmse",
          "gnn_best_rmse_sd", "gnn_best_mae_iqr", "gnn_best_r2",
          "control_gnn_rmse", "control_gnn_rmse_sd", "gnn_best_beats_control"]),
        ("CLUSTEROUT_TABLE_alltier.csv",
         ["endpoint", "n", "gnn_best", "gnn_best_rmse", "gnn_best_rmse_sd",
          "gnn_best_mae_iqr", "gnn_best_r2", "control_gnn_rmse",
          "control_gnn_rmse_sd", "gnn_best_beats_control",
          "classical_best", "classical_best_rmse", "classical_best_rmse_sd",
          "classical_best_mae_iqr", "gap_pct", "gap_vs_pooled_sd", "winner"]),
        ("LOSO_TABLE_alltier.csv",
         ["endpoint", "split", "n", "obs_iqr", "unit", "gnn_best",
          "gnn_best_rmse", "gnn_best_rmse_sd", "gnn_best_mae",
          "gnn_best_mae_iqr", "gnn_best_r2", "control_gnn_rmse",
          "control_gnn_rmse_sd", "gnn_best_beats_control",
          "gnn_best_rmse_heldback", "gnn_best_mae_iqr_heldback"]),
        ("JOB2_MULTISEED_TABLE.csv",
         ["endpoint", "n_classical", "n_gnn", "classical_best",
          "classical_rmse", "classical_rmse_sd", "classical_mae_iqr",
          "classical_rmse_heldback", "gnn_best", "gnn_rmse", "gnn_rmse_sd",
          "gap_rmse", "gap_pct", "gap_vs_control_sd", "gap_vs_pooled_sd",
          "winner_now", "verdict_now", "baseline_best_family",
          "contradicts_baseline"]),
    ]:
        p = os.path.join(HERE, fn)
        if not os.path.exists(p):
            print("\n[absent] %s" % fn)
            continue
        t = pd.read_csv(p)
        keep = [c for c in cols if c in t.columns]
        print("\n" + "=" * 100)
        print(fn + "   (%d rows)" % len(t))
        print("=" * 100)
        print(t[keep].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
