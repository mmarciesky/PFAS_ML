"""Warm the DFT/BDE feature cache for the four test sides round 25 never cached.

Round 25's gnn_run.py dropped exact-SMILES leaks from TEST before caching, so
its cached test blocks are keyed on the leak-dropped SMILES list. Search 27
keeps the whole test set and reports as_shipped and leak_free separately (the
campaign-26 convention), so four test sides -- ppb_human, ppb_rat, mdr1_efflux,
acute_oral_ld50 -- need their own cache entry. Everything else hits.

This is the only expensive featurisation step in search 27; run it once, first.
"""
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L

TARGETS = [("ppb_human", "test"), ("ppb_rat", "test"), ("mdr1_efflux", "test"),
           ("acute_oral_ld50", "test")]

for key, side in TARGETS:
    tr, te, _ = L.load_split(key)
    smi = list(te.smiles if side == "test" else tr.smiles)
    t0 = time.time()
    M, cols = L.dft_block(smi, "%s_%s" % (key, side))
    print("%-20s %-5s n=%-5d cols=%-4d %.0fs" % (key, side, len(smi), len(cols),
                                                 time.time() - t0), flush=True)
print("done")
