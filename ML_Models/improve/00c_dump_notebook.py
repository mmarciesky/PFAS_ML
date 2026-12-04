"""
00c_dump_notebook.py
Dump 'Other_ML_Models (2).ipynb' to a flat text file with cell indices, so the
settled work (section 5b, markdown cell 34, FIXED_XGB_PARAMS) can be read
without re-running anything.
"""
import json
import os

NB = r"C:\Users\nateb\Documents\ML\ML_Models\Other_ML_Models (2).ipynb"
OUT_DIR = r"C:\Users\nateb\Documents\ML\ML_Models\improve\_out"
os.makedirs(OUT_DIR, exist_ok=True)
OUT = os.path.join(OUT_DIR, "00c_notebook_cells.txt")

nb = json.load(open(NB, encoding="utf-8"))
cells = nb["cells"]

with open(OUT, "w", encoding="utf-8") as f:
    for i, c in enumerate(cells):
        src = "".join(c.get("source", []))
        f.write("\n\n===== CELL %d [%s] =====\n" % (i, c["cell_type"]))
        f.write(src)

# index: first non-empty line of each cell
with open(os.path.join(OUT_DIR, "00c_notebook_index.txt"), "w", encoding="utf-8") as f:
    for i, c in enumerate(cells):
        src = "".join(c.get("source", []))
        first = next((l for l in src.splitlines() if l.strip()), "")
        f.write("%4d  %-8s  %s\n" % (i, c["cell_type"], first[:150]))

print("cells:", len(cells))
print(OUT)
