"""Compact view of DFT_CEILING.csv: one model's contrasts, all arms."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd

model = sys.argv[1] if len(sys.argv) > 1 else "claude_blendfw"
subset = sys.argv[2] if len(sys.argv) > 2 else "all"
sg = sys.argv[3] if len(sys.argv) > 3 else "select"
C = pd.read_csv(os.path.join(HERE, "DFT_CEILING.csv"))
d = C[(C.model == model) & (C.track == "leak_free") & (C.subset == subset)
      & (C.seed_group == sg)]
print("%s | subset=%s | seeds=%s   (+ means the DFT block HELPED)"
      % (model, subset, sg))
for arm in ("dft", "logkaw", "logkow", "dft_bde"):
    g = d[d.arm == arm].sort_values("endpoint")
    if not len(g):
        continue
    print("\narm=%s" % arm)
    print("%-22s %5s %10s %10s %9s %7s %9s %7s %8s" % (
        "endpoint", "n", "RMSE ctrl", "RMSE arm", "dRMSE%", "+/-sd", "dMAE%",
        "+/-sd", "R2 arm"))
    for _, r in g.iterrows():
        print("%-22s %5d %10.4f %10.4f %+9.2f %7.2f %+9.2f %7.2f %8.4f" % (
            r.endpoint, int(r.n), r.rmse_control, r.rmse_arm, r.delta_rmse_pct,
            r.rmse_pooled_sd_pct, r.delta_mae_pct, r.mae_pooled_sd_pct,
            r.get("r2_arm", float("nan"))))
    print("%-22s median dRMSE %+6.2f%%  median dMAE %+6.2f%%  "
          "helped(RMSE) %d/%d  helped(MAE) %d/%d  exceeds spread %d/%d"
          % ("", g.delta_rmse_pct.median(), g.delta_mae_pct.median(),
             int(g.rmse_helped.sum()), len(g), int(g.mae_helped.sum()), len(g),
             int(g.rmse_exceeds_spread.sum()), len(g)))
