p = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\gnn.py"
s = open(p, encoding="utf-8").read()

# 1. expose node embeddings so an edge-level head can be attached
old = '''    def forward(self, data):
        x = self.lin_in(data.x)
        e = self.lin_e(data.edge_attr)
        for c in self.convs:
            x = c(x, data.edge_index, e)
        b = data.batch
        return torch.cat([global_add_pool(x, b),
                          global_mean_pool(x, b),
                          global_max_pool(x, b)], dim=-1)'''
new = '''    def node_embed(self, data):
        """Per-atom embeddings, before pooling. Needed by edge-level heads."""
        x = self.lin_in(data.x)
        e = self.lin_e(data.edge_attr)
        for c in self.convs:
            x = c(x, data.edge_index, e)
        return x, e

    def forward(self, data):
        x, _ = self.node_embed(data)
        b = data.batch
        return torch.cat([global_add_pool(x, b),
                          global_mean_pool(x, b),
                          global_max_pool(x, b)], dim=-1)'''
assert s.count(old) == 1
s = s.replace(old, new)

# 2. edge-level network for BDE pretraining
addition = '''

class EdgeNet(nn.Module):
    """Predict a value per BOND (used to pretrain the encoder on BDE itself).

    The BDE must not be in the edge features here - it is the label. So this
    trains the encoder to infer bond strength from structure alone, which makes
    the resulting encoder bond-aware with no XGBoost call at inference time.
    """

    def __init__(self, node_dim, edge_dim, hidden=128, layers=4, dropout=0.1):
        super().__init__()
        self.enc = Encoder(node_dim, edge_dim, hidden, layers, dropout)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + hidden // 2, hidden), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, data):
        x, e = self.enc.node_embed(data)
        i, j = data.edge_index
        # symmetric in the two endpoints: sum and absolute difference
        hi, hj = x[i], x[j]
        feat = torch.cat([hi + hj, (hi - hj).abs(), e], dim=-1)
        return self.head(feat).view(-1)
'''
s = s.rstrip() + "\n" + addition
open(p, "w", encoding="utf-8").write(s)
print("gnn.py patched: node_embed + EdgeNet")
