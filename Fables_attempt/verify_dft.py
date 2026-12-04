import os, sys
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "lib"))
import gnn_run as GR
import datasets as DS, endpoints as EP

print("DFT_COLS =", GR.DFT_COLS)
df = DS.load("boiling_point", EP.ENDPOINTS["boiling_point"])
tr = df[df.split == "train"]
M, cols = GR.graph_feats_for("gnn+dft", list(tr.smiles), "boiling_point_train")
print("gnn+dft block shape:", None if M is None else M.shape)
print("columns used       :", cols)
assert len(cols) == 7, f"expected 7, got {len(cols)}"
Mb, colsb = GR.graph_feats_for("gnn+bdescalars", list(tr.smiles), "boiling_point_train")
print("bdescalars block   :", Mb.shape, "->", len(colsb), "columns")
print("\nOK: DFT arm now receives all 7 features (was 4)")
