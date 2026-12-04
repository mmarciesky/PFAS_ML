"""Per-bond BDE predictions for the 50 Sarkar molecules, then compression into molecule-level scalars.

Featurisation recovered from BDE_ML_clean.ipynb:
    X = [parent_FP(2048) | frag1_FP(2048) | frag2_FP(2048) | solvent_onehot(3)]   = 6147
    Morgan radius 2, 2048 bits, via AllChem.GetMorganFingerprintAsBitVect.

Bond indexing convention recovered from BDE_Table.csv:
    MolFromSmiles(parent) -> RemoveHs -> canonical SMILES -> AddHs -> GetBondWithIdx(i)
    Frag1 = fragment containing the bond's BEGIN atom; Frag2 = the END atom's fragment.

Solvent = Water, per the lab's guidance to use the phase toxicity occurs in.
"""
import pickle, json, os, numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")

HERE  = os.path.dirname(os.path.abspath(__file__))
PAPER = r"C:\Users\nateb\Documents\ML\Toxicology_Model\DNN\papers\sarkar_qrasar"
FP_R, FP_B = 2, 2048
SOLVENT = "Water"
RT = 0.5925                      # kcal/mol at 298 K, for the Boltzmann soft-minimum

mdl = pickle.load(open(os.path.join(HERE, "xgboost_bde_model_optimized.pkl"), "rb"))
enc = pickle.load(open(os.path.join(HERE, "solvent_encoder.pkl"), "rb"))
meta = json.load(open(os.path.join(HERE, "model_metadata.json")))
AD_THR = meta["confidence"]["domain_threshold"]
print(f"BDE model: {type(mdl).__name__}, n_features_in_={mdl.n_features_in_}")
print(f"solvent categories: {list(enc.categories_[0])}  -> using '{SOLVENT}'")
sol = enc.transform(pd.DataFrame({"Solvent": [SOLVENT]}))[0]

def fp(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    a = np.zeros(FP_B, dtype=np.float64)
    if m is not None:
        DataStructs.ConvertToNumpyArray(
            AllChem.GetMorganFingerprintAsBitVect(m, radius=FP_R, nBits=FP_B), a)
    return a

def canon_with_H(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    return Chem.AddHs(Chem.MolFromSmiles(Chem.MolToSmiles(Chem.RemoveHs(m))))

def enumerate_bonds(molH):
    """Every single bond whose removal splits the molecule, with its two radical fragments."""
    out = []
    for b in molH.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE: continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        em = Chem.RWMol(molH)
        em.RemoveBond(i, j)
        for k in (i, j):
            a = em.GetAtomWithIdx(k)
            a.SetNumRadicalElectrons(a.GetNumRadicalElectrons() + 1)
            a.SetNoImplicit(True)
        frags = Chem.GetMolFrags(em.GetMol(), asMols=True, sanitizeFrags=False, frags=None)
        idxs  = Chem.GetMolFrags(em.GetMol())
        if len(frags) != 2: continue                      # ring bond: no split
        which_i = 0 if i in idxs[0] else 1
        f1, f2 = frags[which_i], frags[1 - which_i]
        try:
            s1, s2 = Chem.MolToSmiles(f1), Chem.MolToSmiles(f2)
        except Exception:
            continue
        za, zb = molH.GetAtomWithIdx(i).GetSymbol(), molH.GetAtomWithIdx(j).GetSymbol()
        out.append(dict(bond=b.GetIdx(), i=i, j=j, frag1=s1, frag2=s2,
                        bond_type="-".join(sorted([za, zb])),
                        ring=b.IsInRing()))
    return out

M = pd.read_csv(os.path.join(PAPER, "m1_molecules_50.csv"))
rows = []
for _, r in M.iterrows():
    molH = canon_with_H(r.SMILES)
    if molH is None: continue
    psmi = Chem.MolToSmiles(molH)
    pfp = fp(psmi)
    bonds = enumerate_bonds(molH)
    if not bonds: continue
    X = np.vstack([np.hstack([pfp, fp(b["frag1"]), fp(b["frag2"]), sol]) for b in bonds])
    assert X.shape[1] == mdl.n_features_in_, (X.shape, mdl.n_features_in_)
    pred = mdl.predict(X)
    for b, p in zip(bonds, pred):
        rows.append(dict(ID=int(r.ID), **b, bde=float(p)))
B = pd.DataFrame(rows)
B.to_csv(os.path.join(PAPER, "m1_bde_perbond.csv"), index=False)
print(f"\npredicted {len(B)} bonds across {B.ID.nunique()} molecules "
      f"(median {B.groupby('ID').size().median():.0f} bonds/molecule)")
print(B.bond_type.value_counts().to_string())
print(f"\nBDE range {B.bde.min():.1f} to {B.bde.max():.1f} kcal/mol")

# ---------------------------------------------------------------- scalars
def softmin(v):
    v = np.asarray(v, float)
    if len(v) == 0: return np.nan
    m = v.min()
    return m - RT * np.log(np.exp(-(v - m) / RT).sum())

def longest_pf_run(mol):
    good = [a.GetIdx() for a in mol.GetAtoms()
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() == 0
            and sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() == 9) >= 2]
    if not good: return 0
    gs, seen, best = set(good), set(), 0
    for st in good:
        if st in seen: continue
        stack, comp = [st], set()
        while stack:
            k = stack.pop()
            if k in comp: continue
            comp.add(k)
            for nb in mol.GetAtomWithIdx(k).GetNeighbors():
                if nb.GetIdx() in gs and nb.GetIdx() not in comp: stack.append(nb.GetIdx())
        seen |= comp; best = max(best, len(comp))
    return best

HEAD = [Chem.MolFromSmarts(s) for s in
        ["C(=O)[OX2H1]", "S(=O)(=O)[OX2H1]", "[OX2H1]", "[NX3]", "P(=O)([OX2H1])"]]

def scalars_for(gid, g, smiles):
    mol = Chem.MolFromSmiles(smiles)
    molH = canon_with_H(smiles)
    d = {"ID": gid}
    allv = g.bde.values
    # family 1 - global shape of the BDE distribution
    d.update({"all_min": allv.min(), "all_max": allv.max(), "all_mean": allv.mean(),
              "all_med": np.median(allv), "all_std": allv.std(), "all_range": np.ptp(allv),
              "all_softmin": softmin(allv), "all_iqr": np.subtract(*np.percentile(allv,[75,25])),
              "n_bonds": len(allv),
              "n_below_90": int((allv < 90).sum()), "n_below_100": int((allv < 100).sum()),
              "frac_below_100": float((allv < 100).mean())})
    # family 2 - per bond class
    for bt, tag in [("C-F","CF"), ("C-C","CC"), ("C-H","CH"), ("C-O","CO"),
                    ("C-S","CS"), ("H-O","HO"), ("C-N","CN"), ("F-H","FH")]:
        v = g.loc[g.bond_type == bt, "bde"].values
        d[f"{tag}_n"] = len(v)
        for stat, fn in [("min", np.min), ("mean", np.mean), ("max", np.max), ("std", np.std)]:
            d[f"{tag}_{stat}"] = fn(v) if len(v) else np.nan
        d[f"{tag}_softmin"] = softmin(v)
    # family 3 - ring vs chain
    for flag, tag in [(True, "ring"), (False, "chain")]:
        v = g.loc[g.ring == flag, "bde"].values
        d[f"{tag}_n"] = len(v)
        d[f"{tag}_min"] = v.min() if len(v) else np.nan
        d[f"{tag}_mean"] = v.mean() if len(v) else np.nan
    # family 4 - head group neighbourhood
    hidx = set()
    for patt in HEAD:
        if patt is None: continue
        for m in mol.GetSubstructMatches(patt): hidx.update(m)
    nearhead = g[g.apply(lambda r: (r["i"] in hidx) or (r["j"] in hidx), axis=1)]
    d["head_n"] = len(nearhead)
    d["head_min"] = nearhead.bde.min() if len(nearhead) else np.nan
    d["head_mean"] = nearhead.bde.mean() if len(nearhead) else np.nan
    d["head_softmin"] = softmin(nearhead.bde.values)
    # family 5 - perfluoro chain context
    pf = longest_pf_run(mol)
    nF = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)
    d.update({"pf_run": pf, "n_F": nF, "heavy": mol.GetNumHeavyAtoms(),
              "F_ratio": nF / max(mol.GetNumHeavyAtoms(), 1)})
    cf = g.loc[g.bond_type == "C-F", "bde"].values
    d["CF_mean_x_pfrun"] = (cf.mean() * pf) if len(cf) else np.nan
    d["CF_min_minus_CC_min"] = (d["CF_min"] - d["CC_min"]) if (d["CF_n"] and d["CC_n"]) else np.nan
    # family 6 - weakest-bond identity
    w = g.loc[g.bde.idxmin()]
    d["weakest_is_CF"] = int(w.bond_type == "C-F")
    d["weakest_is_CC"] = int(w.bond_type == "C-C")
    d["weakest_is_CH"] = int(w.bond_type == "C-H")
    d["weakest_in_ring"] = int(bool(w.ring))
    d["gap_min_to_2nd"] = float(np.sort(allv)[1] - allv.min()) if len(allv) > 1 else np.nan
    return d

S = pd.DataFrame([scalars_for(gid, g, M.set_index("ID").loc[gid, "SMILES"])
                  for gid, g in B.groupby("ID")]).set_index("ID")
# drop all-NaN and zero-variance columns
S = S.loc[:, S.notna().any()]
keep = [c for c in S.columns if S[c].nunique(dropna=True) > 1]
S = S[keep]
S.to_csv(os.path.join(PAPER, "m1_bde_scalars.csv"))
print(f"\n{S.shape[1]} usable BDE scalars for {S.shape[0]} molecules")
print(f"columns: {list(S.columns)}")
print(f"\nNaN per column (max {S.isna().sum().max()} of {len(S)}):")
print(S.isna().sum()[S.isna().sum() > 0].to_string() or "  none")

