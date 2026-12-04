import os, sys, json, glob, tempfile
tmp = os.path.join(tempfile.gettempdir(), "nbtest")
os.makedirs(tmp, exist_ok=True)
os.environ["NOTEBOOK_OUT"] = tmp
sys.path.insert(0, r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib")
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")

import make_notebook as MN
print("OUT ->", MN.OUT)

import endpoints as EP
key = "boiling_point"
nb = MN.build(key, EP.ENDPOINTS[key])
print("cells:", len(nb["cells"]))
# round-trip through json to be sure it is serialisable and valid
p = os.path.join(tmp, "probe.ipynb")
json.dump(nb, open(p, "w"), indent=1)
back = json.load(open(p))
print("json round-trip OK, cells:", len(back["cells"]))

src = "".join("".join(c["source"]) for c in back["cells"])
for probe in ["Section A", "Section B", "Section C", "Section D",
              "gnn+bdescalars", "bde_known", "RESULTS_DIR", "gnn_run.run"]:
    print(f"  {probe:18s}", "present" if probe in src else "MISSING")
print("linux path in notebook source:", src.count("/home/claude/rebuilds"))

# every code cell must have trailing newlines on all but the last line
bad = 0
for c in back["cells"]:
    L = c["source"]
    for line in L[:-1]:
        if not line.endswith("\n"):
            bad += 1
print("source lines missing trailing newline:", bad)
