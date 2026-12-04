import io

# --- graph_features.build_graphs: accept precomputed bde_maps -----------------
p = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\graph_features.py"
s = open(p, encoding="utf-8").read()

old = '''def build_graphs(smiles, y=None, with_bde=True, graph_feats=None,
                 solvent="Water", verbose=False):'''
new = '''def build_graphs(smiles, y=None, with_bde=True, graph_feats=None,
                 solvent="Water", verbose=False, bde_maps=None):'''
assert s.count(old) == 1
s = s.replace(old, new)

old2 = '''    smiles = list(smiles)
    bde_maps = None
    if with_bde:
        if verbose:
            print(f"  per-bond BDE for {len(smiles)} molecules...", flush=True)
        bde_maps = per_bond_bde(smiles, solvent=solvent, verbose=verbose)'''
new2 = '''    smiles = list(smiles)
    if not with_bde:
        bde_maps = None
    elif bde_maps is None:
        if verbose:
            print(f"  per-bond BDE for {len(smiles)} molecules...", flush=True)
        bde_maps = per_bond_bde(smiles, solvent=solvent, verbose=verbose)'''
assert s.count(old2) == 1
s = s.replace(old2, new2)
open(p, "w", encoding="utf-8").write(s)
print("graph_features patched")

# --- gnn_run: pass the cached maps, drop the dead loop ------------------------
p2 = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\gnn_run.py"
t = open(p2, encoding="utf-8").read()

oldA = '''        dtr, ktr = gfx.build_graphs(
            list(tr.smiles), tr.y.values, with_bde=with_bde,
            graph_feats=GFtr_s, verbose=False)
        dte, kte = gfx.build_graphs(
            list(te.smiles), te.y.values, with_bde=with_bde,
            graph_feats=GFte_s, verbose=False)
        # build_graphs re-derives BDE; inject the cached maps instead
        for d, idx, bm in ((dtr, ktr, bm_tr), (dte, kte, bm_te)):
            pass  # graphs already carry BDE from the cached pass below
'''
newA = '''        dtr, ktr = gfx.build_graphs(
            list(tr.smiles), tr.y.values, with_bde=with_bde,
            graph_feats=GFtr_s, verbose=False,
            bde_maps=bm_tr if with_bde else None)
        dte, kte = gfx.build_graphs(
            list(te.smiles), te.y.values, with_bde=with_bde,
            graph_feats=GFte_s, verbose=False,
            bde_maps=bm_te if with_bde else None)
'''
assert t.count(oldA) == 1
t = t.replace(oldA, newA)
open(p2, "w", encoding="utf-8").write(t)
print("gnn_run patched")
