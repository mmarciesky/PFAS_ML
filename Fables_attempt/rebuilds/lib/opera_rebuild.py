"""Rebuild OPERA's published method: PaDEL 2.21 -> GA descriptor selection -> distance-weighted kNN.

Mansouri et al. J Cheminform 2018;10:10. Their pipeline, as described in the paper:
  * PaDEL 2.21, 1,444 2D descriptors
  * filtered (constant / near-constant / highly correlated removed)
  * genetic-algorithm selection down to ~10-16 descriptors per endpoint
  * distance-weighted kNN, k optimised over 3-7, 5-fold CV on the training set

The GA-selected subset is NOT published - it lives in the model binaries and the SI - so this
re-runs the selection rather than restoring it. That is a rebuild of their METHOD, which is what
they published, and the test is whether it lands on their printed numbers.
"""
import os, sys, math, json, tempfile, subprocess
import numpy as np, pandas as pd

ENV = {k: v for k, v in os.environ.items() if k not in ("JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS")}


def padel_descriptors(smiles, cache_path=None, threads=2):
    """1,444 PaDEL 2D descriptors, in input order. Cached to parquet."""
    if cache_path and os.path.exists(cache_path):
        return pd.read_parquet(cache_path)
    tmp = tempfile.mkdtemp()
    smi = os.path.join(tmp, "m.smi")
    with open(smi, "w") as fh:
        for i, s in enumerate(smiles):
            fh.write(f"{s}\t{i}\n")
    out = os.path.join(tmp, "d.csv")
    code = (
        "from padelpy import padeldescriptor;"
        f"padeldescriptor(mol_dir={smi!r}, d_file={out!r}, d_2d=True, d_3d=False,"
        f" fingerprints=False, retainorder=True, threads={threads}, maxruntime=-1)"
    )
    subprocess.run([sys.executable, "-c", code], env=ENV, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    d = pd.read_csv(out)
    d = d.drop(columns=[c for c in d.columns if c.lower() == "name"], errors="ignore")
    d = d.apply(pd.to_numeric, errors="coerce")
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        d.to_parquet(cache_path)
    return d


def prefilter(Xtr, Xte, corr_cut=0.95, miss_cut=0.10):
    """OPERA's stated pre-GA filtering: drop near-constant, heavily missing, and correlated pairs."""
    X = Xtr.copy()
    keep = [c for c in X.columns if X[c].isna().mean() <= miss_cut]
    X = X[keep]
    med = X.median()
    X = X.fillna(med)
    keep = [c for c in X.columns if X[c].std() > 1e-8]
    X = X[keep]
    # correlation prune, greedy, keeping the earlier column
    c = X.corr().abs().to_numpy()
    cols = list(X.columns)
    drop = set()
    for i in range(len(cols)):
        if cols[i] in drop:
            continue
        hits = np.where(c[i] > corr_cut)[0]
        for j in hits:
            if j > i:
                drop.add(cols[j])
    cols = [x for x in cols if x not in drop]
    return Xtr[cols].fillna(med[cols]), Xte[cols].fillna(med[cols]), cols


def ga_select(X, y, n_feat=12, pop=40, gens=25, k=5, seed=0, cv=3, verbose=False):
    """Genetic algorithm over descriptor subsets, fitness = CV Q2 of a distance-weighted kNN."""
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    Xs = StandardScaler().fit_transform(X)
    n = Xs.shape[1]

    def fitness(mask):
        idx = np.where(mask)[0]
        if len(idx) < 2:
            return -9
        m = KNeighborsRegressor(n_neighbors=k, weights="distance")
        return cross_val_score(m, Xs[:, idx], y, cv=cv, scoring="r2", n_jobs=-1).mean()

    P = np.zeros((pop, n), bool)
    for i in range(pop):
        P[i, rng.choice(n, size=n_feat, replace=False)] = True
    F = np.array([fitness(p) for p in P])
    for g in range(gens):
        order = np.argsort(-F)
        P, F = P[order], F[order]
        elite = max(2, pop // 5)
        newP = [P[i].copy() for i in range(elite)]
        while len(newP) < pop:
            a, b = P[rng.integers(elite)], P[rng.integers(elite)]
            child = np.where(rng.random(n) < 0.5, a, b)
            on = np.where(child)[0]
            if len(on) > n_feat:
                child[rng.choice(on, len(on) - n_feat, replace=False)] = False
            elif len(on) < n_feat:
                off = np.where(~child)[0]
                child[rng.choice(off, n_feat - len(on), replace=False)] = True
            # mutate: swap one in for one out
            if rng.random() < 0.3:
                on = np.where(child)[0]; off = np.where(~child)[0]
                child[rng.choice(on)] = False; child[rng.choice(off)] = True
            newP.append(child)
        P = np.array(newP)
        F = np.array([fitness(p) for p in P])
        if verbose and g % 5 == 0:
            print(f"    gen {g:3d}  best Q2 {F.max():.4f}", flush=True)
    best = P[np.argmax(F)]
    return list(np.array(X.columns)[best]), float(F.max())


def fit_knn(Xtr, ytr, Xte, cols, k_range=(3, 4, 5, 6, 7), cv=5):
    """Distance-weighted kNN with k optimised by CV on the training set, as OPERA describes."""
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr[cols])
    A, B = sc.transform(Xtr[cols]), sc.transform(Xte[cols])
    best_k, best_q = None, -9
    for k in k_range:
        q = cross_val_score(KNeighborsRegressor(n_neighbors=k, weights="distance"),
                            A, ytr, cv=cv, scoring="r2", n_jobs=-1).mean()
        if q > best_q:
            best_k, best_q = k, q
    m = KNeighborsRegressor(n_neighbors=best_k, weights="distance").fit(A, ytr)
    return m.predict(B), best_k, best_q
