"""
Stage 1 on the ECOTOX ASCII release.

Purpose: unpack the archive, then report exactly what is in it --- file names,
row counts, column names. No filtering yet. Stage 2 does the PFAS work.

The point of a separate stage 1 is that every later count depends on which
column holds the CAS number and which holds the endpoint. Guess those and the
whole analysis is quietly wrong. So we look first.
"""

import zipfile
from pathlib import Path

import pandas as pd

DL = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl")
ZIP = DL / "ecotox_ascii_12_15_2026.zip"
OUT = DL / "ecotox"

OUT.mkdir(parents=True, exist_ok=True)

if not any(OUT.rglob("*.txt")):
    print(f"unpacking {ZIP.name} ...")
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(OUT)
    print("unpacked")
else:
    print("already unpacked")

print("\n=== files, largest first ===")
files = sorted(OUT.rglob("*.txt"), key=lambda p: p.stat().st_size, reverse=True)
for p in files[:30]:
    print(f"  {p.relative_to(OUT)}   {p.stat().st_size / 1e6:8.2f} MB")

# ECOTOX ships pipe-delimited text. Confirm that rather than assume it.
print("\n=== headers of the files that matter ===")
for name in ("chemicals.txt", "tests.txt", "results.txt", "species.txt"):
    hits = list(OUT.rglob(name))
    if not hits:
        print(f"  {name}: NOT FOUND")
        continue
    p = hits[0]
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        head = fh.readline().rstrip("\n")
    cols = head.split("|")
    print(f"\n  {name}  ({len(cols)} columns)")
    for c in cols:
        print(f"      {c}")

print("\n=== row counts ===")
for name in ("chemicals.txt", "tests.txt", "results.txt", "species.txt"):
    hits = list(OUT.rglob(name))
    if not hits:
        continue
    p = hits[0]
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        n = sum(1 for _ in fh) - 1
    print(f"  {name:20s} {n:>10,} rows")
