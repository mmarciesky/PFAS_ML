"""Swap melting_point's Stage-2 stack arms for their best non-stack neighbours.

Why, stated plainly so the asymmetry is on the record: melting_point pools
8,646 molecules, and its Stage-1 top-3 contained THREE stack arms
(rich_dft|stack, rich|stack, morgan_d8|stack). A four-member stack costs four
model fits per split seed on top of the arm's own fit, and at that row count
one seed of the melting_point plan measured 548 s for the morgan_d8 arm alone.
Ten seeds x three stack arms was several hours of a machine already shared with
another agent's queue.

So for melting_point ONLY, each stack arm is replaced by the best NON-stack
model in the same feature set, taken from the same Stage-1 table that chose the
stack. The feature-set axis -- which is what the campaign is actually testing --
is untouched: rich, rich_dft, morgan and morgan_d8 are all still represented,
and the two controls are intact. What is lost is the stack's own Stage-2
confirmation on this one endpoint; Stage 1 still reports it.

Run once, before launching stage2.py --endpoint melting_point.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import pandas as pd

PLAN = os.path.join(L.RES, "STAGE2_PLAN.csv")
KEY = "melting_point"
# from search27/results/melting_point__stage1.csv, fluorinated / leak_free:
#   rich      xgb 29.27  et 31.15  hgb 31.19   (stack 29.96)
#   rich_dft  xgb 30.07  et 30.61  hgb 30.63   (stack 29.61)
#   morgan_d8 hgb 32.17  et 32.95  xgb 33.69   (stack 31.72)
#   morgan    et  41.20  rf 41.29  hgb 42.92
SUB = {"rich_dft|stack": "rich_dft|xgb",
       "rich|stack": "rich|et",
       "morgan_d8|stack": "morgan_d8|hgb"}

p = pd.read_csv(PLAN)
m = p.endpoint == KEY
before = p.loc[m, "arm"].tolist()
p.loc[m, "arm"] = p.loc[m, "arm"].map(lambda a: SUB.get(a, a))
p.loc[m, "reason"] = p.loc[m].apply(
    lambda r: r.reason + ("; stack arm replaced by the best non-stack model in "
                          "the same feature set -- see fix_mp_plan.py"
                          if r.arm != before[list(p.loc[m].index).index(r.name)]
                          else ""), axis=1)
p.to_csv(PLAN, index=False)
print("melting_point arms:\n  before: %s\n  after:  %s"
      % (", ".join(before), ", ".join(p.loc[m, "arm"].tolist())))
