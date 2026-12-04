"""Collect every *_gnn*.csv into one table and extract the decisive comparisons.

Three questions, in order of how much they matter:

 Q1  Does per-bond BDE on the edge beat the same BDE compressed to 75
     molecule-level scalars?            gnn+bde  vs  gnn+bdescalars
 Q2  Does BDE on the edge help at all?  gnn+bde  vs  gnn
 Q3  Does pretraining add anything?     +pre(...) vs the matching scratch arm

Reported per three-tier subset, because the whole project's experience is that
a model can win "all" and lose "run>=4 (PFAS)", which is the cell that matters.
"""
import os, glob, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

frames = []
for p in sorted(glob.glob(os.path.join(RES, "*_gnn*.csv"))):
    if p.endswith("_preds.csv"):
        continue
    try:
        d = pd.read_csv(p)
    except Exception:
        continue
    if {"endpoint", "model", "subset", "rmse"} <= set(d.columns):
        frames.append(d)

if not frames:
    print("no GNN results yet")
    sys.exit(0)

A = pd.concat(frames, ignore_index=True)
A = A.drop_duplicates(subset=["endpoint", "model", "subset"], keep="last")
A.to_csv(os.path.join(RES, "GNN_ALL.csv"), index=False)
print(f"collected {len(A)} rows over {A.endpoint.nunique()} endpoints, "
      f"{A.model.nunique()} arms\n")


def pivot(subset):
    s = A[A.subset == subset]
    return s.pivot_table(index="endpoint", columns="model", values="rmse")


def delta(subset, new, base):
    """percent change in RMSE, new vs base. negative = new is better."""
    P = pivot(subset)
    if new not in P.columns or base not in P.columns:
        return None
    d = ((P[new] - P[base]) / P[base] * 100).dropna()
    n = A[(A.subset == subset)].groupby("endpoint")["n"].max()
    out = pd.DataFrame({"base_rmse": P[base], "new_rmse": P[new],
                        "pct": d, "n": n}).dropna(subset=["pct"])
    return out.sort_values("pct")


SUBSETS = ["all", "fluorinated", "run>=4 (PFAS)"]
QUESTIONS = [
    ("Q1  per-bond BDE vs aggregated BDE scalars", "gnn+bde", "gnn+bdescalars"),
    ("Q2  per-bond BDE vs no BDE at all", "gnn+bde", "gnn"),
    ("Q3  DFT scalars vs nothing", "gnn+dft", "gnn"),
    ("Q4  BDE edge + DFT vs BDE edge alone", "gnn+bde+dft", "gnn+bde"),
]

lines = []
for title, new, base in QUESTIONS:
    lines.append("=" * 78)
    lines.append(title + f"   ({new}  vs  {base})")
    lines.append("=" * 78)
    for sub in SUBSETS:
        d = delta(sub, new, base)
        if d is None or not len(d):
            lines.append(f"\n  [{sub}]  not available yet")
            continue
        med = d.pct.median()
        helped = int((d.pct < 0).sum())
        lines.append(f"\n  [{sub}]  median {med:+.1f}%   helps {helped}/{len(d)} endpoints")
        for ep, r in d.iterrows():
            lines.append(f"     {ep:30s} n={int(r['n']):5d}  "
                         f"{r['base_rmse']:9.4f} -> {r['new_rmse']:9.4f}  {r['pct']:+6.1f}%")
    lines.append("")

# pretraining arms, if any
pre = [m for m in A.model.unique() if "+pre(" in m]
if pre:
    lines.append("=" * 78)
    lines.append("Q5  transfer learning")
    lines.append("=" * 78)
    for m in sorted(pre):
        base = m.split("+pre(")[0]
        for sub in SUBSETS:
            d = delta(sub, m, base)
            if d is None or not len(d):
                continue
            lines.append(f"\n  {m}  vs  {base}   [{sub}]  "
                         f"median {d.pct.median():+.1f}%  helps {int((d.pct<0).sum())}/{len(d)}")
            for ep, r in d.iterrows():
                lines.append(f"     {ep:30s} n={int(r['n']):5d}  "
                             f"{r['base_rmse']:9.4f} -> {r['new_rmse']:9.4f}  {r['pct']:+6.1f}%")
    lines.append("")

txt = "\n".join(lines)
open(os.path.join(RES, "GNN_SUMMARY.txt"), "w", encoding="utf-8").write(txt)
print(txt)

# wide per-subset tables for the report
with pd.ExcelWriter(os.path.join(RES, "GNN_TABLES.xlsx")) as xl:
    for sub in SUBSETS + ["non-fluorinated"]:
        P = pivot(sub)
        if len(P):
            P.round(4).to_excel(xl, sheet_name=sub.replace(">=", "ge").replace(" ", "_")[:31])
print("\nwrote GNN_ALL.csv, GNN_SUMMARY.txt, GNN_TABLES.xlsx")
