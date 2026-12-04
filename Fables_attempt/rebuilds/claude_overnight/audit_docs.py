"""Coverage audit: is every result file actually written up somewhere?

Read-only. Walks results/ and claude_overnight/results/, and checks each file
against ROUND25_FINAL_REPORT.md, ROUND25_PROGRESS_LOG.md, REPORT.md,
GNN_REPORT.md and OPERA_REBUILD.md. A file counts as covered if its own
basename is cited, or if the route+endpoint it represents is discussed.

Prints an UNCOVERED list. That list is the to-do; everything else is already
written down.
"""
import os, glob, re, collections

ROOT = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
DOCS = ["ROUND25_FINAL_REPORT.md", "ROUND25_PROGRESS_LOG.md", "REPORT.md",
        "GNN_REPORT.md", "OPERA_REBUILD.md", "README.md"]

text = {}
for d in DOCS:
    p = os.path.join(ROOT, d)
    text[d] = open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else ""
ALL = "\n".join(text.values())

ROUTES = {"_noise.csv": "noise sweep", "_nodebde.csv": "node-level BDE",
          "_curve.csv": "learning curve", "_perfeat.csv": "per-feature ablation",
          "_claude.csv": "my open-source tier"}


def covered(fname):
    """Cited by name, or its route+endpoint pair is discussed in prose."""
    stem = os.path.basename(fname)
    if stem in ALL:
        return "cited by name"
    for suffix, label in ROUTES.items():
        if stem.endswith(suffix):
            ep = stem[: -len(suffix)]
            # endpoint named within 3000 chars of the route label somewhere
            for doc, t in text.items():
                for m in re.finditer(re.escape(label), t):
                    window = t[max(0, m.start() - 3000): m.start() + 3000]
                    if ep in window:
                        return f"route discussed in {doc}"
            return ""
    return ""


rows, uncovered = [], []
for base, tag in [(os.path.join(ROOT, "results"), "results"),
                  (os.path.join(ROOT, "claude_overnight", "results"), "mine")]:
    for f in sorted(glob.glob(os.path.join(base, "*"))):
        if os.path.isdir(f):
            continue
        why = covered(f)
        rows.append((tag, os.path.basename(f), why))
        if not why:
            uncovered.append((tag, os.path.basename(f)))

by = collections.Counter(t for t, _, w in rows if w)
print(f"{len(rows)} result files scanned; {len(rows) - len(uncovered)} covered, "
      f"{len(uncovered)} not.")
print("covered by area:", dict(by))

if uncovered:
    print("\n--- UNCOVERED (needs writing up) ---")
    for tag, name in uncovered:
        print(f"  [{tag}] {name}")
else:
    print("\nEverything is written up.")

# which endpoints have a notebook?
nbdir = os.path.join(ROOT, "claude_overnight", "notebooks")
have = {os.path.basename(p).replace(".ipynb", "")
        for p in glob.glob(os.path.join(nbdir, "*.ipynb"))} if os.path.isdir(nbdir) else set()
eps = sorted({os.path.basename(p).replace("_claude.csv", "")
              for p in glob.glob(os.path.join(ROOT, "claude_overnight", "results", "*_claude.csv"))} |
             {os.path.basename(p).replace("_perfeat.csv", "")
              for p in glob.glob(os.path.join(ROOT, "results", "*_perfeat.csv"))})
print(f"\nnotebooks present: {len(have)} of {len(eps)} endpoints")
missing = [e for e in eps if e not in have]
if missing:
    print("  missing notebooks:", ", ".join(missing))
