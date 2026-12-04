import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_repeated_holdout import FIXED_XGB_PARAMS, SEEDS_SELECT, fmt, score_params

d = np.load(os.path.join(HERE, "_cache", "reduction_5b.npz"), allow_pickle=True)
X, y, g, c = d["X"], d["y"], d["groups"].astype(str), d["charge"].astype(str)
m = json.load(open(os.path.join(HERE, "_cache", "reduction_5b_meta.json")))
t = time.time()
r = score_params(X, y, g, FIXED_XGB_PARAMS, SEEDS_SELECT, m["n_cat"], c)
print("elapsed", round(time.time() - t, 1), "s for 5 fits")
print(fmt(r, "fixed"))
