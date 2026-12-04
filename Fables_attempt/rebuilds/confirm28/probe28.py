"""What cluster-out GNN results already exist, and with which arms/seeds."""
import glob
import os

import pandas as pd

C26 = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\campaign26\results"

for f in sorted(glob.glob(os.path.join(C26, "*cluster_out*gnn.csv"))):
    t = pd.read_csv(f)
    s = t[(t.track == "as_shipped") & (t.subset == "all")]
    print(os.path.basename(f))
    if not len(s):
        print("   (empty)")
        continue
    print("   n_test=%s" % int(s.n.iloc[0]))
    for m, g in s.groupby("model"):
        print("   %-34s seeds=%s" % (m, sorted(g.seed.astype(int).tolist())))
