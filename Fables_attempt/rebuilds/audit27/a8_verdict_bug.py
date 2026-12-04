"""AUDIT 8: does aggregate26._verdict grant a 'win' when BOTH sides have no
spread? The module docstring claims 'an arm with sd = 0 gets no free pass'."""
import os, sys, numpy as np
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
sys.path.insert(0, os.path.join(R, "campaign26"))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "lib"))
sys.path.insert(0, os.path.join(R, "claude_overnight"))
import aggregate26 as AG

cases = [
    ("both sides 1 seed (sd=0 / sd=0)", 0.0109, 0.0, 0.0),
    ("winner 1 seed, loser 2 seeds",    0.0109, 0.0, 0.0010),
    ("winner 3 seeds, loser 1 seed",    0.0109, 0.0050, 0.0),
    ("normal, gap below both sds",      0.0010, 0.0050, 0.0040),
    ("tiny gap, both sd = 0",           1e-9,   0.0, 0.0),
    ("tiny gap, both sd = nan",         1e-9,   float("nan"), float("nan")),
]
print("%-34s %-10s %-9s %-9s %-14s %-8s %-8s" %
      ("case", "gap", "sd_win", "sd_lose", "verdict", "a", "b"))
for name, gap, sw, sl in cases:
    v, a, b = AG._verdict(gap, sw, sl)
    print("%-34s %-10.2e %-9s %-9s %-14s %-8s %-8s"
          % (name, gap, sw, sl, v, a, b))
print("""
READ: criterion a = gap/sd(loser), criterion b = gap/pooled. The docstring's
fallback covers only the case where ONE side has sd=0: the pooled sd then uses
the other side's sd. When BOTH sides have sd=0 or nan (i.e. one seed each, or a
deterministic arm vs a one-seed arm) the list `sds` is empty, pooled is nan,
ctrl is nan, so BOTH a and b become +inf and the verdict is 'win' for ANY
positive gap, however small -- with zero evidence about reproducibility.
""")
print("The one row currently in CLUSTEROUT_TABLE_alltier.csv hits this path:")
print("  radiative_efficiency fold0: gnn_best_seeds=1 (sd 0.0),")
print("  control_gnn sd 0.0 -> gnn_best_beats_control = 'win'.")
print("  Re-evaluated:", AG._verdict(0.0576 - 0.0467, 0.0, 0.0))
