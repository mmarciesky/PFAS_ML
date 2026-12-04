"""Collect search 27's own graph arms into GNN_SCREEN_search27.csv.

These are the arms round 25 never ran: the three frozen encoders WITHOUT
per-bond BDE on the edges, and the multi-task encoder this campaign pretrained
(search27/pretrain_multitask.py). One seed each, so they rank but do not
confirm; `gnn` and `gnn+bde` are re-run inside the same script at the same
budget so the new arms have a like-for-like control rather than being compared
to round 25's 3-seed numbers.

The track is `leak_free` by search 27's own InChIKey leak mask, which is
stricter than round 25's exact-SMILES drop; GNN_SCREEN_round25.csv is labelled
`leak_free_exact` for that reason and the two should not be mixed inside one
comparison without saying so.
"""
import os
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import pandas as pd

if __name__ == "__main__":
    fs = sorted(glob.glob(os.path.join(L.RES, "*__stage1gnn.csv")))
    if not fs:
        raise SystemExit("no search-27 graph results yet")
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["source"] = "search27 stage1_gnn.py (1 seed)"
    d["source_file"] = d.endpoint.map(
        lambda k: "search27/results/%s__stage1gnn.csv" % k)
    out = os.path.join(L.RES, "GNN_SCREEN_search27.csv")
    d.to_csv(out, index=False)
    print("wrote %s (%d rows, %d arms, %d endpoints)"
          % (out, len(d), d.model.nunique(), d.endpoint.nunique()))
    piv = d[(d.track == "leak_free") & (d.subset == "all")].pivot_table(
        index="endpoint", columns="model", values="mae_over_iqr")
    pd.set_option("display.width", 220)
    print(piv.round(3).to_string())
