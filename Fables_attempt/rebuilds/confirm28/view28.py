"""Print CONFIRM_TABLE.csv for the round-28 endpoints only."""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("solubility_ph68", "fraction_unbound", "radiative_efficiency",
        "mdr1_efflux", "hlm_clearance", "water_solubility")

t = pd.read_csv(os.path.join(HERE, "CONFIRM_TABLE.csv"))
t = t[t.endpoint.isin(KEYS)]
if len(sys.argv) > 1:
    t = t[t.endpoint.isin(sys.argv[1:])]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
show = ["endpoint", "arm", "arm_kind", "seeds", "n_test", "mae", "mae_sd",
        "mae_over_iqr", "r2", "r2_sd", "mae_pct_gain_vs_control",
        "mae_gap_vs_pooled_sd", "mae_gap_vs_control_sd", "mae_verdict",
        "measured_in"]
for tier in ("all", "fluorinated"):
    for sg in ("select", "held_back"):
        v = t[(t.tier == tier) & (t.seed_group == sg)]
        if not len(v):
            continue
        print("\n##### tier=%s seeds=%s" % (tier, sg))
        print(v[[c for c in show if c in v.columns]].to_string(index=False))
    v = t[(t.tier == tier) & t.seed_group.isna()]
    if len(v):
        print("\n##### tier=%s  reference rows (NOT comparable)" % tier)
        print(v[["endpoint", "arm", "arm_kind", "mae", "r2"]].to_string(index=False))
