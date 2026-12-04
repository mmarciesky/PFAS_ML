"""
pfas_dft_features.py
--------------------
Predict Nate's seven DFT-derived properties for an ARBITRARY list of SMILES.

This is a generalisation of two scripts in C:\\Users\\nateb\\Documents\\ML\\ML_Models:
    predict_props.py          (six scalar properties, hardcoded to one 50-molecule file)
    bde_predict_scalars.py    (per-bond BDE -> molecule-level scalars, same hardcoding)
Featurisation, protonation/solvent conventions and the bond-indexing convention are
taken from those scripts unchanged. Only the input plumbing is generalised.

Protonation / solvent conventions, carried over verbatim from predict_props.py:
    logKaw, logKow        -> neutral        (an anion does not partition into air or octanol)
    oxidation, reduction  -> anionic        (deprotonated in water; no solvent input exists)
    HOMO-LUMO gap         -> BOTH, water    (defined either way, so let the data decide)
    dipole                -> neutral, water (an anion's dipole is origin-dependent)

Every model also ships a training fingerprint set and a domain_threshold, so each
prediction can carry an applicability-domain similarity. Use it: these models were
trained on Nate's DFT set and most endpoint compounds are outside it.
"""
import os, json, pickle, warnings
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, Descriptors, Crippen, Lipinski, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", message=".*InconsistentVersionWarning.*")
warnings.filterwarnings("ignore", category=UserWarning)

MODELS = os.environ.get("PFAS_MODELS", "/home/claude/rebuilds/models_src")
NB, FP_R = 2048, 2
RT = 0.5925                      # kcal/mol at 298 K, Boltzmann soft-minimum
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_R, fpSize=NB)
DESC = {n: f for n, f in Descriptors._descList}

SCALAR_PROPS = ["logKow", "logKaw", "dipole", "gap_neutral", "gap_anionic",
                "oxidation", "reduction"]


# ------------------------------------------------------------------ featurisers
def _morgan(m):
    a = np.zeros(NB, dtype=np.float64)
    DataStructs.ConvertToNumpyArray(_gen.GetFingerprint(m), a)
    return a


def _desc_block(mols, cols, medians):
    out = np.zeros((len(mols), len(cols)))
    for j, c in enumerate(cols):
        f = DESC.get(c)
        for i, m in enumerate(mols):
            try:
                v = f(m) if f else np.nan
            except Exception:
                v = np.nan
            if v is None or not np.isfinite(v):
                v = (medians or {}).get(c, 0.0)
            out[i, j] = v
    return out


_PART12 = [Crippen.MolLogP, Crippen.MolMR, Descriptors.TPSA, Descriptors.MolWt,
           lambda m: m.GetNumHeavyAtoms(), Lipinski.NumRotatableBonds,
           Lipinski.NumHAcceptors, Lipinski.NumHDonors, Descriptors.RingCount,
           Descriptors.FractionCSP3, Descriptors.BalabanJ, Descriptors.BertzCT]

_CF3 = Chem.MolFromSmarts("[CX4](F)(F)F")
_CF2 = Chem.MolFromSmarts("[CX4](F)(F)")


def _gap_scalars(mols):
    rows = []
    for m in mols:
        nF = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 9)
        heavy = m.GetNumHeavyAtoms()
        rows.append([Descriptors.MolWt(m), nF / max(heavy, 1), nF,
                     len(m.GetSubstructMatches(_CF3)), len(m.GetSubstructMatches(_CF2))])
    return np.array(rows)


def _onehot(cats, value, n):
    v = np.zeros(n)
    cats = list(cats)
    if value in cats:
        v[cats.index(value)] = 1.0
    return v


def _flags(enc, n_mols, solvent=None, protonation=None):
    parts = []
    if solvent is not None and "solvent" in enc:
        parts.append(np.tile(_onehot(enc["solvent"].categories_[0], solvent, 4), (n_mols, 1)))
    if protonation is not None and "protonation" in enc:
        parts.append(np.tile(_onehot(enc["protonation"].categories_[0], protonation, 2), (n_mols, 1)))
    return np.hstack(parts) if parts else np.zeros((n_mols, 0))


def _load(target):
    mdl = pickle.load(open(os.path.join(MODELS, target + "_model.pkl"), "rb"))
    ep = os.path.join(MODELS, target + "_encoders.pkl")
    enc = pickle.load(open(ep, "rb")) if os.path.exists(ep) else {}
    if not isinstance(enc, dict):
        enc = {}
    mp = os.path.join(MODELS, target + "_metadata.json")
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    fp_path = os.path.join(MODELS, target + "_training_fps.pkl")
    tfps = pickle.load(open(fp_path, "rb")) if os.path.exists(fp_path) else None
    return mdl, enc, meta, tfps


def _ad_sim(FP, tfps):
    """Max Tanimoto similarity of each query to the model's training set."""
    if tfps is None:
        return np.full(len(FP), np.nan)
    # training_fps are stored as lists of RDKit ExplicitBitVect; convert explicitly.
    try:
        if isinstance(tfps, (list, tuple)) and len(tfps) and hasattr(tfps[0], "GetNumBits"):
            T = np.zeros((len(tfps), tfps[0].GetNumBits()), dtype=np.float64)
            for i, bv in enumerate(tfps):
                arr = np.zeros(bv.GetNumBits(), dtype=np.int8)
                DataStructs.ConvertToNumpyArray(bv, arr)
                T[i] = arr
        else:
            T = np.asarray(tfps, dtype=np.float64)
    except Exception:
        return np.full(len(FP), np.nan)
    if T.ndim != 2:
        return np.full(len(FP), np.nan)
    # Some models store the flag-augmented vector (2050 / 2054 bits). Tanimoto is taken
    # on the STRUCTURAL block only, so trim the stored vectors back to the fingerprint width.
    if T.shape[1] > FP.shape[1]:
        T = T[:, :FP.shape[1]]
    elif T.shape[1] < FP.shape[1]:
        return np.full(len(FP), np.nan)
    qn = FP.sum(1)[:, None]
    tn = T.sum(1)[None, :]
    inter = FP @ T.T
    with np.errstate(divide="ignore", invalid="ignore"):
        tan = inter / (qn + tn - inter)
    tan = np.nan_to_num(tan, nan=0.0)
    return tan.max(1)


# ------------------------------------------------------------------ public: scalars
def predict_dft_scalars(smiles, with_ad=True, verbose=False):
    """
    smiles : iterable of SMILES strings
    returns: DataFrame indexed 0..n-1, one row per input (NaN rows for unparsable SMILES),
             columns = the seven properties + optional *_adsim / *_indomain columns.
    """
    smiles = list(smiles)
    mols, ok = [], []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) and s.strip() else None
        if m is not None:
            mols.append(m); ok.append(i)
    out = pd.DataFrame(index=range(len(smiles)), dtype=float)
    out["smiles"] = smiles
    if not mols:
        return out
    FP = np.array([_morgan(m) for m in mols])
    P12 = np.array([[f(m) for f in _PART12] for m in mols])
    GS = _gap_scalars(mols)
    n = len(mols)

    specs = [
        ("logKow",              "logKow",              lambda e: np.hstack([FP, P12])),
        ("logKaw",              "logKaw",              lambda e: np.hstack([FP, P12])),
        ("dipole",              "dipole_moment",       lambda e: np.hstack([FP, _desc_block(mols, e["descriptor_cols"], e.get("descriptor_medians")), _flags(e, n, solvent="Water", protonation="Neutral")])),
        ("gap_neutral",         "homo_lumo_gap",       lambda e: np.hstack([FP, GS, _flags(e, n, solvent="Water", protonation="Neutral")])),
        ("gap_anionic",         "homo_lumo_gap",       lambda e: np.hstack([FP, GS, _flags(e, n, solvent="Water", protonation="Anionic")])),
        ("oxidation",           "oxidation_potential", lambda e: np.hstack([FP, _flags(e, n, protonation="Anionic")])),
        ("reduction",           "reduction_potential", lambda e: np.hstack([FP, _desc_block(mols, e["descriptor_cols"], e.get("descriptor_medians")), _flags(e, n, protonation="Anionic")])),
    ]
    for col, target, build in specs:
        mdl, enc, meta, tfps = _load(target)
        X = build(enc)
        want = getattr(mdl, "n_features_in_", X.shape[1])
        if X.shape[1] != want:
            raise ValueError(f"{col}: built {X.shape[1]} features, model wants {want}")
        p = mdl.predict(X)
        out.loc[ok, col] = p
        if with_ad:
            sim = _ad_sim(FP, tfps)
            out.loc[ok, col + "_adsim"] = sim
            thr = (meta.get("confidence") or {}).get("domain_threshold")
            if thr is not None:
                out.loc[ok, col + "_indomain"] = (sim >= thr).astype(float)
        if verbose:
            print(f"  {col:14s} ok  n={len(p)}  mean {np.nanmean(p):8.3f}  sd {np.nanstd(p):7.3f}")
    return out


# ------------------------------------------------------------------ public: BDE
_HEAD = [Chem.MolFromSmarts(s) for s in
         ["C(=O)[OX2H1]", "S(=O)(=O)[OX2H1]", "[OX2H1]", "[NX3]", "P(=O)([OX2H1])"]]


def _fp_smi(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    a = np.zeros(NB, dtype=np.float64)
    if m is not None:
        DataStructs.ConvertToNumpyArray(
            AllChem.GetMorganFingerprintAsBitVect(m, radius=FP_R, nBits=NB), a)
    return a


def _canon_with_H(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return Chem.AddHs(Chem.MolFromSmiles(Chem.MolToSmiles(Chem.RemoveHs(m))))


def _enumerate_bonds(molH):
    out = []
    for b in molH.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE:
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        em = Chem.RWMol(molH)
        em.RemoveBond(i, j)
        for k in (i, j):
            a = em.GetAtomWithIdx(k)
            a.SetNumRadicalElectrons(a.GetNumRadicalElectrons() + 1)
            a.SetNoImplicit(True)
        g = em.GetMol()
        frags = Chem.GetMolFrags(g, asMols=True, sanitizeFrags=False)
        idxs = Chem.GetMolFrags(g)
        if len(frags) != 2:
            continue
        wi = 0 if i in idxs[0] else 1
        try:
            s1, s2 = Chem.MolToSmiles(frags[wi]), Chem.MolToSmiles(frags[1 - wi])
        except Exception:
            continue
        za, zb = molH.GetAtomWithIdx(i).GetSymbol(), molH.GetAtomWithIdx(j).GetSymbol()
        out.append(dict(bond=b.GetIdx(), i=i, j=j, frag1=s1, frag2=s2,
                        bond_type="-".join(sorted([za, zb])), ring=b.IsInRing()))
    return out


def _softmin(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return np.nan
    m = v.min()
    return m - RT * np.log(np.exp(-(v - m) / RT).sum())


def _longest_pf_run(mol):
    good = [a.GetIdx() for a in mol.GetAtoms()
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() == 0
            and sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() == 9) >= 2]
    if not good:
        return 0
    gs, seen, best = set(good), set(), 0
    for st in good:
        if st in seen:
            continue
        stack, comp = [st], set()
        while stack:
            k = stack.pop()
            if k in comp:
                continue
            comp.add(k)
            for nb in mol.GetAtomWithIdx(k).GetNeighbors():
                if nb.GetIdx() in gs and nb.GetIdx() not in comp:
                    stack.append(nb.GetIdx())
        seen |= comp
        best = max(best, len(comp))
    return best


def predict_bde_scalars(smiles, solvent="Water", batch=400, verbose=False):
    """Per-bond BDE for each molecule, compressed to molecule-level scalars.
    Returns a DataFrame indexed 0..n-1 aligned to the input list."""
    smiles = list(smiles)
    mdl = pickle.load(open(os.path.join(MODELS, "xgboost_bde_model_optimized.pkl"), "rb"))
    enc = pickle.load(open(os.path.join(MODELS, "solvent_encoder.pkl"), "rb"))
    sol = enc.transform(pd.DataFrame({"Solvent": [solvent]}))[0]

    # Batched: enumerate bonds for a chunk of molecules, then ONE predict call per chunk.
    # Fragment fingerprints are memoised - fragments repeat heavily across a dataset.
    _fpcache = {}
    def fpc(smi):
        v = _fpcache.get(smi)
        if v is None:
            v = _fp_smi(smi); _fpcache[smi] = v
        return v

    rows = []
    buf_X, buf_meta = [], []

    def flush():
        if not buf_X:
            return
        X = np.vstack(buf_X)
        pred = mdl.predict(X)
        for (idx, b), p in zip(buf_meta, pred):
            rows.append(dict(ID=idx, **b, bde=float(p)))
        buf_X.clear(); buf_meta.clear()

    for idx, s in enumerate(smiles):
        molH = _canon_with_H(s) if isinstance(s, str) and s.strip() else None
        if molH is None:
            continue
        bonds = _enumerate_bonds(molH)
        if not bonds:
            continue
        pfp = fpc(Chem.MolToSmiles(molH))
        for b in bonds:
            buf_X.append(np.hstack([pfp, fpc(b["frag1"]), fpc(b["frag2"]), sol]))
            buf_meta.append((idx, b))
        if len(buf_X) >= 20000:
            flush()
        if verbose and idx and idx % 1000 == 0:
            print(f"    ...{idx}/{len(smiles)} molecules")
    flush()
    if not rows:
        return pd.DataFrame(index=range(len(smiles)))
    B = pd.DataFrame(rows)

    recs = []
    for gid, g in B.groupby("ID"):
        mol = Chem.MolFromSmiles(smiles[gid])
        d = {"ID": gid}
        allv = g.bde.values
        d.update({"bde_min": allv.min(), "bde_max": allv.max(), "bde_mean": allv.mean(),
                  "bde_med": float(np.median(allv)), "bde_std": allv.std(),
                  "bde_range": float(np.ptp(allv)), "bde_softmin": _softmin(allv),
                  "bde_iqr": float(np.subtract(*np.percentile(allv, [75, 25]))),
                  "n_bonds": len(allv), "n_below_90": int((allv < 90).sum()),
                  "n_below_100": int((allv < 100).sum()), "frac_below_100": float((allv < 100).mean())})
        for bt, tag in [("C-F", "CF"), ("C-C", "CC"), ("C-H", "CH"), ("C-O", "CO"),
                        ("C-S", "CS"), ("H-O", "HO"), ("C-N", "CN")]:
            v = g.loc[g.bond_type == bt, "bde"].values
            d[f"{tag}_n"] = len(v)
            for stat, fn in [("min", np.min), ("mean", np.mean), ("max", np.max), ("std", np.std)]:
                d[f"{tag}_{stat}"] = float(fn(v)) if len(v) else np.nan
            d[f"{tag}_softmin"] = _softmin(v)
        for flag, tag in [(True, "ring"), (False, "chain")]:
            v = g.loc[g.ring == flag, "bde"].values
            d[f"{tag}_n"] = len(v)
            d[f"{tag}_min"] = float(v.min()) if len(v) else np.nan
            d[f"{tag}_mean"] = float(v.mean()) if len(v) else np.nan
        hidx = set()
        if mol is not None:
            for patt in _HEAD:
                if patt is None:
                    continue
                for mt in mol.GetSubstructMatches(patt):
                    hidx.update(mt)
        nh = g[g.apply(lambda r: (r["i"] in hidx) or (r["j"] in hidx), axis=1)]
        d["head_n"] = len(nh)
        d["head_min"] = float(nh.bde.min()) if len(nh) else np.nan
        d["head_mean"] = float(nh.bde.mean()) if len(nh) else np.nan
        d["head_softmin"] = _softmin(nh.bde.values)
        pf = _longest_pf_run(mol) if mol is not None else 0
        nF = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9) if mol is not None else 0
        heavy = mol.GetNumHeavyAtoms() if mol is not None else 1
        d.update({"pf_run": pf, "n_F": nF, "heavy": heavy, "F_ratio": nF / max(heavy, 1)})
        cf = g.loc[g.bond_type == "C-F", "bde"].values
        d["CF_mean_x_pfrun"] = float(cf.mean() * pf) if len(cf) else np.nan
        d["CF_min_minus_CC_min"] = (d["CF_min"] - d["CC_min"]) if (d["CF_n"] and d["CC_n"]) else np.nan
        w = g.loc[g.bde.idxmin()]
        d["weakest_is_CF"] = int(w.bond_type == "C-F")
        d["weakest_is_CC"] = int(w.bond_type == "C-C")
        d["weakest_is_CH"] = int(w.bond_type == "C-H")
        d["weakest_in_ring"] = int(bool(w.ring))
        d["gap_min_to_2nd"] = float(np.sort(allv)[1] - allv.min()) if len(allv) > 1 else np.nan
        recs.append(d)
    S = pd.DataFrame(recs).set_index("ID")
    return S.reindex(range(len(smiles)))


def all_features(smiles, with_bde=True, with_ad=True, verbose=False):
    """Scalars + BDE scalars, concatenated, aligned to the input list."""
    sc = predict_dft_scalars(smiles, with_ad=with_ad, verbose=verbose)
    if not with_bde:
        return sc
    bd = predict_bde_scalars(smiles, verbose=verbose)
    bd.columns = [f"bde__{c}" for c in bd.columns]
    return pd.concat([sc, bd], axis=1)
