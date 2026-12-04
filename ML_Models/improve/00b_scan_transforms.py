"""
00b_scan_transforms.py
Find every .py under ML\ that calls an encoder .transform(...) -- i.e. every
place a categorical one-hot block could be built -- and show whether the call
goes through match_category (fixed) or passes a raw value (possible bug site).
"""
import os
import re

ROOT = r"C:\Users\nateb\Documents\ML"
OUT_DIR = os.path.join(ROOT, "ML_Models", "improve", "_out")
os.makedirs(OUT_DIR, exist_ok=True)
OUT = os.path.join(OUT_DIR, "00b_transform_sites.txt")

SKIP_DIRS = {"site-packages", "__pycache__", ".ipynb_checkpoints", ".git", "node_modules"}
CALL = re.compile(r"\.transform\(")

rows = []
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
    for fn in filenames:
        if not fn.endswith(".py"):
            continue
        path = os.path.join(dirpath, fn)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                src = f.readlines()
        except OSError:
            continue
        for i, line in enumerate(src, 1):
            if CALL.search(line):
                tag = "MATCHED" if "match_category" in line else "RAW?   "
                rows.append("%s  %s:%d: %s" % (tag, path, i, line.strip()[:180]))

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(rows))
print("\n".join(rows))
print("\nsites:", len(rows))
print("report:", OUT)
