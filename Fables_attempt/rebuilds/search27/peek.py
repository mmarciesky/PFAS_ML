"""Quick look at one Stage-1 CSV: MAE by feature set x model, one subset/track."""
import sys
import pandas as pd
pd.set_option("display.width", 200)
f, sub, track = sys.argv[1], sys.argv[2], sys.argv[3]
d = pd.read_csv(f)
d = d[(d.subset == sub) & (d.track == track)]
print(f, sub, track, " n=", d.n.max())
print(d.pivot_table(index="feature_set", columns="model", values="mae").round(4)
      .to_string())
print("\nbest 10 by MAE:")
print(d.sort_values("mae")[["feature_set", "model", "n", "mae", "mae_over_iqr",
                            "rmse", "r2"]].head(10).round(4).to_string(index=False))
