"""Leave CPU headroom for ComfyUI / interactive use.

The box has 8 cores / 16 threads. Idle priority already keeps the machine
responsive, but capping torch's thread pool means the dataloader never tries
to own every core in the first place. PFAS_THREADS overrides.
"""
P = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\gnn_run.py"
s = open(P, encoding="utf-8").read()
old = """import numpy as np
import pandas as pd
import torch

import endpoints as EP"""
new = """import numpy as np
import pandas as pd
import torch

# Leave cores free so ComfyUI and interactive work stay comfortable. The GPU
# side is handled by gpu_watchdog.ps1, which suspends these jobs outright while
# a generation is running.
_THREADS = int(os.environ.get("PFAS_THREADS", "4"))
try:
    torch.set_num_threads(_THREADS)
except Exception:
    pass
os.environ.setdefault("OMP_NUM_THREADS", str(_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_THREADS))

import endpoints as EP"""
assert s.count(old) == 1, s.count(old)
open(P, "w", encoding="utf-8").write(s.replace(old, new))
print("gnn_run.py: torch threads capped at 4 (PFAS_THREADS overrides)")
