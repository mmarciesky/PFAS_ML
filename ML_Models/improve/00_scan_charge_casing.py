"""
00_scan_charge_casing.py
Step 0 of the reduction/dipole improvement work.

Finds every place in the ML tree that touches charge class / protonation, so we
can tell whether the 'lowercase charge_class -> all-zero one-hot' bug is fixed
everywhere a feature vector gets built, not just in src/property_utils.py.

Writes a report to improve/_out/00_charge_casing_scan.txt.
"""
import os
import re

ROOT = r"C:\Users\nateb\Documents\ML"
OUT_DIR = os.path.join(ROOT, "ML_Models", "improve", "_out")
os.makedirs(OUT_DIR, exist_ok=True)
OUT = os.path.join(OUT_DIR, "00_charge_casing_scan.txt")

SKIP_DIRS = {"site-packages", "__pycache__", ".ipynb_checkpoints", ".git", "node_modules"}
PAT = re.compile(
    r"get_protonation_state|charge_class|protonation|match_category|"
    r"handle_unknown|GetFormalCharge|anionic|Anionic|cationic|Cationic",
    re.IGNORECASE,
)

lines = []
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
    for fn in filenames:
        if not (fn.endswith(".py") or fn.endswith(".ipynb")):
            continue
        path = os.path.join(dirpath, fn)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.readlines()
        except OSError:
            continue
        for i, line in enumerate(content, 1):
            if PAT.search(line):
                lines.append("%s:%d: %s" % (path, i, line.rstrip()[:200]))

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# Per-file counts, so the long notebook JSON lines do not drown the .py hits
from collections import Counter

counts = Counter(l.split(".py:")[0] + ".py" if ".py:" in l else l.split(".ipynb:")[0] + ".ipynb"
                 for l in lines)
with open(OUT, "a", encoding="utf-8") as f:
    f.write("\n\n==== PER-FILE HIT COUNTS ====\n")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        f.write("%6d  %s\n" % (v, k))

print("total hits:", len(lines))
print("report:", OUT)
