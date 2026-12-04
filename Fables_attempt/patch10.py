import os
P = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\chain.py"
s = open(P, encoding="utf-8").read()

old = '''JOBS = [
    # name,                 args
    ("pre_patents_bde", ["pretrain.py", "--corpus", "patents", "--with-bde",
                         "--n-max", "40000", "--epochs", "60"]),
    ("pre_patents",     ["pretrain.py", "--corpus", "patents",
                         "--n-max", "40000", "--epochs", "60"]),
    ("pre_bde",         ["pretrain.py", "--corpus", "bde",
                         "--n-max", "30000", "--epochs", "60"]),
    ("gnn_scratch",     ["run_all_gnn.py", "scratch"]),
    ("gnn_transfer",    ["run_all_gnn.py", "transfer"]),
    ("summary",         ["gnn_summary.py"]),
]'''
new = '''# Scratch arms first: they are the primary deliverable and they answer the
# per-bond-vs-aggregated question. Pretraining and transfer are the extension,
# and they are no use if the scratch baseline is not in hand.
JOBS = [
    ("gnn_scratch",     ["run_all_gnn.py", "scratch"]),
    ("summary_scratch", ["gnn_summary.py"]),
    ("pre_patents_bde", ["pretrain.py", "--corpus", "patents", "--with-bde",
                         "--n-max", "40000", "--epochs", "60"]),
    ("pre_patents",     ["pretrain.py", "--corpus", "patents",
                         "--n-max", "40000", "--epochs", "60"]),
    ("pre_bde",         ["pretrain.py", "--corpus", "bde",
                         "--n-max", "30000", "--epochs", "60"]),
    ("gnn_transfer",    ["run_all_gnn.py", "transfer"]),
    ("summary",         ["gnn_summary.py"]),
]'''
assert s.count(old) == 1, s.count(old)
open(P, "w", encoding="utf-8").write(s.replace(old, new))
print("chain.py: scratch arms moved ahead of pretraining")

# drop the BP results that were produced with the partial DFT block
for f in ["boiling_point_gnn.csv", "boiling_point_gnn_preds.npz",
          "GNN_ALL.csv", "_chain.json"]:
    p = os.path.join(r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\results", f)
    if os.path.exists(p):
        os.remove(p)
        print("removed stale", f)
