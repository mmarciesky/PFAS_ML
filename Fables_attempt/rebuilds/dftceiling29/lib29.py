"""Round 29: does the DFT ML feature block improve the BEST classical model?

The question
------------
claude_overnight/best_models.py builds the classical tier, and its header says
it is "Independent of Nate's DFT ML features by design". Its featurisation is
RDKit descList + a hand-written fluorine block + MACCS + Morgan r2 + Morgan r3
and NO DFT properties. Those models win most endpoints. So nobody has ever run
the project's best model with and without the DFT block; every DFT number so
far is against a weaker control (the ablation's plain fingerprint baseline, or
search 27's `rich` block, which deliberately excludes the fluorine block and
Morgan r3).

This module adds exactly one axis to best_models: extra COLUMNS appended to its
own matrix. Nothing in best_models.py, baseline/, campaign26/, confirm28/ or
search27/ is edited. ensure_split, build_matrix, clean, model_zoo, fit_predict
and oof_blend are imported unchanged, following baseline/run_tiers.py and
campaign26/lib26.py. FIXED_XGB_PARAMS and the zoo are untouched: cell 32
records a 40-trial Optuna study losing to them.

The arms
--------
    asis        best_models' own matrix                       <- control
    dft         + the 7 molecule-level DFT scalars            <- the test
    dft_bde     + the 7 scalars + the ~75 aggregated BDE scalars
    logkaw      + logKaw alone   (prior evidence: strongest single feature)
    logkow      + logKow alone   (prior evidence: near useless)

The 7 scalars are the SAME seven the gnn+dft arm uses, taken from the same
place: lib/featcache.get -> lib/pfas_dft_features.all_features, column names
exactly gnn_run.DFT_COLS. They are not re-derived here.

Row identity
------------
Every arm of one endpoint uses ONE row set and ONE split. The usable-row mask
comes from best_models.build_matrix (structural featurisation) and is applied
to the DFT block too, so a molecule the DFT model could not parse is NOT
dropped from the DFT arms only -- it is imputed by best_models.clean from the
TRAIN median, like any other missing descriptor. Each output row carries
sha1 digests of the train SMILES, the test SMILES and the mask, and
audit29.py refuses to form a contrast whose digests disagree.

Two blends, both reported
-------------------------
  claude_blend    NNLS weights fitted per arm, from a seed-42 out-of-fold pass
                  over the TRAINING rows (campaign26's economy: weights fixed,
                  base models refitted at every seed, so this arm's sd is a
                  LOWER BOUND).
  claude_blendfw  the SAME fixed weights for every arm, read from
                  baseline/results/<key>_tiers.csv. This is the cleanest paired
                  contrast in the file: identical rows, identical split,
                  identical seeds, identical blend weights, and the DFT columns
                  the only thing that changes.
The per-model arms (ridge/rf/et/hgb/xgb/svr) have no weight-fitting step at all
and their spread is complete.

Seeds: SELECT 42-46 for anything reported as the answer, HELD_BACK 47-51 never
selected on and reported separately. Imported from campaign26/lib26.py.
"""
import os
import sys
import hashlib
import warnings

_THREADS = int(os.environ.get("CLAUDE_THREADS", "3"))
os.environ.setdefault("OMP_NUM_THREADS", str(_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_THREADS))

# lib/datasets.py defaults to Linux paths and lib/pfas_dft_features.py defaults
# PFAS_MODELS to one too. campaign26/run_classical.py fixes this by importing
# gnn_run for its side effects; gnn_run imports torch, which this CPU-only job
# has no use for, so the identical env vars are set directly -- they are the
# same literals best_models.py and search27/lib27.py already set, and they are
# set BEFORE lib/datasets.py is first imported below.
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")
os.environ.setdefault("OPERA_DIR", r"C:\Users\nateb\Documents\ML\Fables_attempt\stage\opera")
os.environ.setdefault("FANG_DIR", r"C:\Users\nateb\Documents\ML\Fables_attempt\stage\adme")
_ED = r"C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data"
os.environ.setdefault("NICEATM_DIR", os.path.join(_ED, "T1_bio_acute_oral_LD50", "data"))
os.environ.setdefault("THYROID_DIR", os.path.join(_ED, "T1_bio_thyroid_in_vitro", "data"))
os.environ.setdefault("HODNE_DIR", os.path.join(_ED, "T1_env_radiative_efficiency_GWP", "data"))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, os.path.join(ROOT, "lib"), os.path.join(ROOT, "claude_overnight"),
           os.path.join(ROOT, "campaign26")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import best_models as BM        # sets its own copies of the env vars above too
import endpoints as EP
import datasets as DS
import protocol as P
import featcache
import lib26 as L26

SELECT = L26.SELECT
HELD_BACK = L26.HELD_BACK
score26 = L26.score26
agg26 = L26.agg26
seed_group = L26.seed_group

# atmospheric_oh_rate raises NotImplementedError in lib/datasets.py (the Vreact
# Zenodo deposit is not downloaded and downloading it is Nate's to authorise),
# so 14 of the 15 Tier-1 endpoints are reachable. Stated, not quietly skipped.
UNAVAILABLE = {"atmospheric_oh_rate": "Vreact Zenodo deposit not downloaded"}
KEYS = [k for k, _ in sorted(EP.ENDPOINTS.items(),
                             key=lambda kv: kv[1].get("order", 99))
        if k not in UNAVAILABLE]

# gnn_run.DFT_COLS verbatim. gnn_run's own comment records why these are the
# emitted names and not the display names: an earlier run used dipole_moment /
# oxidation_potential / reduction_potential, which do not exist, so only 4 of
# the 7 features ever reached the model.
DFT7 = ["logKow", "logKaw", "dipole", "gap_neutral", "gap_anionic",
        "oxidation", "reduction"]

# arm -> (scalar columns to append, whether to append every bde__ column)
ARMS = {
    "asis":    ([], False),
    "dft":     (DFT7, False),
    "dft_bde": (DFT7, True),
    "logkaw":  (["logKaw"], False),
    "logkow":  (["logKow"], False),
}
CONTROL = "asis"


def sha(x):
    return hashlib.sha1("\n".join(map(str, x)).encode()).hexdigest()[:16]


# ------------------------------------------------------------------- the data

_D = {}


def load_split(key):
    """(train_df, test_df, split_origin) -- best_models.run_endpoint's own prep.

    Same rows baseline/BASELINE_TABLE.csv, campaign26's job-2 tier and
    search27's stage 1 were scored on, so the f"{key}_train" / f"{key}_test"
    cache tags below hit both feature caches.
    """
    if key in _D:
        return _D[key]
    spec = EP.ENDPOINTS[key]
    df = DS.load(key, spec)
    ycol = "y" if "y" in df.columns else df.columns[1]
    df = df[df[ycol].notna() & df["smiles"].notna()].copy()
    if ycol != "y":
        df = df.rename(columns={ycol: "y"})
    df, origin = BM.ensure_split(df)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    _D[key] = (tr, te, origin)
    return _D[key]


def dft_frame(smiles, tag):
    """The DFT/BDE feature frame for these rows, aligned 1:1 to `smiles`.

    lib/featcache.get keys on the sha256 of the SMILES list, so where round 25
    or search 27 already computed this block for the same rows it is read from
    rebuilds/cache/<tag>_<hash>.parquet and no XGBoost BDE pass runs. The
    alignment assertion is not decoration: featcache stores the input SMILES in
    a column, and if a cache entry were ever keyed to a different row order the
    DFT arms would be silently misaligned with their own labels, which looks
    exactly like "the DFT block does not help".
    """
    smiles = list(smiles)
    F = featcache.get(smiles, tag)
    assert len(F) == len(smiles), "%s: %d cached rows for %d smiles" % (
        tag, len(F), len(smiles))
    if "smiles" in F.columns:
        bad = [i for i, (a, b) in enumerate(zip(list(F["smiles"]), smiles))
               if str(a) != str(b)]
        assert not bad, "%s: cached DFT block is not row-aligned (%d rows differ, " \
                        "first at %d)" % (tag, len(bad), bad[0])
    return F


def bde_cols(F):
    """Every aggregated BDE scalar. all_features prefixes them bde__."""
    return sorted(c for c in F.columns if c.startswith("bde__")
                  and not c.endswith(("_adsim", "_indomain")))


def arm_matrix(key, arm):
    """(Xtr, Xte, ytr, yte, smi_tr, smi_te, meta) for one arm of one endpoint.

    The usable-row mask is best_models' own, from the STRUCTURAL featurisation,
    and is therefore identical for every arm. Imputation and the zero-variance
    drop are best_models.clean, fitted on TRAIN only.
    """
    tr, te, origin = load_split(key)
    smi_tr, smi_te = list(tr.smiles), list(te.smiles)
    Xtr_s, ok_tr = BM.build_matrix(smi_tr, "%s_train" % key)
    Xte_s, ok_te = BM.build_matrix(smi_te, "%s_test" % key)

    scal, want_bde = ARMS[arm]
    cols = []
    if scal or want_bde:
        Ftr = dft_frame(smi_tr, "%s_train" % key)
        Fte = dft_frame(smi_te, "%s_test" % key)
        cols = list(scal)
        if want_bde:
            b = bde_cols(Ftr)
            assert b == bde_cols(Fte), "%s: train/test BDE columns differ" % key
            cols += b
        missing = [c for c in cols if c not in Ftr.columns]
        assert not missing, "%s: DFT columns absent from the feature frame: %s" % (
            key, missing)
        Dtr = np.nan_to_num(np.clip(Ftr[cols].to_numpy(float), -1e12, 1e12),
                            nan=np.nan)
        Dte = np.nan_to_num(np.clip(Fte[cols].to_numpy(float), -1e12, 1e12),
                            nan=np.nan)
        Xtr_s = np.hstack([Xtr_s, Dtr.astype(np.float32)])
        Xte_s = np.hstack([Xte_s, Dte.astype(np.float32)])

    Xtr, Xte, keep = BM.clean(Xtr_s[ok_tr], Xte_s[ok_te])
    ytr = tr.y.to_numpy(float)[ok_tr]
    yte = te.y.to_numpy(float)[ok_te]
    smi_tr = [s for s, k in zip(smi_tr, ok_tr) if k]
    smi_te = [s for s, k in zip(smi_te, ok_te) if k]
    meta = dict(split_origin=origin, n_feats=int(Xtr.shape[1]),
                n_feats_before_clean=int(len(keep)),
                n_dft_cols=len(cols), dft_cols=",".join(cols),
                sha_train_smiles=sha(smi_tr), sha_test_smiles=sha(smi_te),
                sha_ok=sha(np.concatenate([ok_tr, ok_te]).astype(int).tolist()),
                n_train=len(ytr), n_test=len(yte))
    return Xtr, Xte, ytr, yte, smi_tr, smi_te, meta


def leak_mask_for(key, smi_tr, smi_te):
    """baseline/run_tiers.py's rule: the frozen manifest where it covers the
    endpoint, else computed, so these rows are judged exactly as the baseline
    table's rows were."""
    m = P.manifest_leak_mask(key, smi_te, how="inchikey")
    if m is None:
        return P.leak_mask(smi_tr, smi_te, how="inchikey"), "computed"
    return m, "manifest"


def baseline_weights(key, zoo_keys):
    """The seed-0 OOF blend weights baseline/run_tiers.py fitted on THIS split
    with THIS zoo and THESE rows. Used for the fixed-weight contrast, which is
    the only blend comparison with no weight-fitting asymmetry at all."""
    p = os.path.join(ROOT, "baseline", "results", "%s_tiers.csv" % key)
    if not os.path.exists(p):
        return None
    try:
        import json
        w = json.loads(pd.read_csv(p).blend_weights.iloc[0])
    except Exception:
        return None
    if set(w) != set(zoo_keys):
        return None
    return {k: float(v) for k, v in w.items()}


def groups_for(key, origin):
    """oof_blend's folds are grouped only where the SPLIT is a family holdout,
    which is run_tiers.py's rule for the shipped-split tier. Masked by the same
    usable-row mask the matrices are, so it lines up with ytr."""
    tr, _, _ = load_split(key)
    if "family" not in tr.columns or "leave-family-out" not in origin:
        return None
    _, ok_tr = BM.build_matrix(list(tr.smiles), "%s_train" % key)
    return tr["family"].to_numpy()[ok_tr]
