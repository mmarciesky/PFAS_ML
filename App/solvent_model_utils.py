"""
Multi-solvent property prediction utilities (dipole moment, HOMO-LUMO gap).

The feature layout is read from metadata['training_info']['feature_order'] rather
than being hardcoded, so a model carrying an RDKit descriptor block loads without
a code change here. Supported blocks:

    'fingerprint'   Morgan bits (radius 2, 2048)
    'solvent'       one-hot from encoders['solvent']
    'charge_class'  one-hot from encoders['charge_class'] (alias: 'protonation')
    'scalars'       named by encoders['scalar_cols'], else SCALAR_ORDER
    'descriptors'   named by encoders['descriptor_cols'], non-finite entries
                    filled from encoders['descriptor_medians']

Block order is load-bearing and comes from the model's own metadata. Models saved
before feature_order existed fall back to the old inference-from-width path.

Two things differ from the redox and partition models:

  * Predictions are solvent-specific. The same molecule has a different dipole
    and a different gap in each solvent, so the caller must supply one.
  * Charge class is derived from the SMILES formal charge, which is also how it
    was derived at training time. See CHARGE CLASS NOTE below.
"""

import json
import pickle
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors
from rdkit.DataStructs import CreateFromBitString

FP_RADIUS = 2
FP_BITS = 2048

# Scalar descriptors for the HOMO-LUMO model, in training order. Only used when the
# encoders do not carry their own 'scalar_cols' list.
SCALAR_ORDER = ["mw", "fluorination_ratio", "n_F", "n_CF3", "n_CF2"]

MODEL_SPECS = {
    "dipole_moment": {
        "target": "dipole_moment_debye",
        "label": "Dipole moment",
        "unit": "Debye",
        "scalars": False,
    },
    "homo_lumo_gap": {
        "target": "homo_lumo_gap_eV",
        "label": "HOMO-LUMO gap",
        "unit": "eV",
        "scalars": True,
    },
}


# ============================================================================
# LOADING
# ============================================================================

def load_solvent_model(prefix, model_dir="ML_Models"):
    """
    Load a multi-solvent model and its confidence artifacts.

    Returns (model, encoders, training_fps, metadata). training_fps is None when
    the model was saved without applicability-domain artifacts -- callers should
    handle that rather than assume AD is available.
    """
    model_dir = Path(model_dir)
    with open(model_dir / f"{prefix}_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(model_dir / f"{prefix}_metadata.json", "r") as f:
        metadata = json.load(f)

    enc_path = model_dir / f"{prefix}_encoders.pkl"
    if enc_path.exists():
        with open(enc_path, "rb") as f:
            encoders = pickle.load(f)
    else:
        # Fall back to the separately-pickled encoders the dipole cell writes.
        encoders = {}
        for key, fname in [("solvent", f"{prefix}_solvent_encoder.pkl"),
                           ("protonation", f"{prefix}_protonation_encoder.pkl")]:
            p = model_dir / fname
            if p.exists():
                with open(p, "rb") as f:
                    encoders[key] = pickle.load(f)
    if "solvent" not in encoders or charge_encoder(encoders) is None:
        raise FileNotFoundError(
            f"{prefix}: could not find both solvent and charge_class encoders in {model_dir}"
        )

    fps_path = model_dir / f"{prefix}_training_fps.pkl"
    if fps_path.exists():
        with open(fps_path, "rb") as f:
            training_fps = pickle.load(f)
    else:
        training_fps = None

    return model, encoders, training_fps, metadata


def solvent_options(encoders):
    """Solvents the model was actually trained on, straight off the encoder."""
    return list(encoders["solvent"].categories_[0])


def get_confidence(metadata):
    """Returns (pooled conformal_90, domain_threshold). Either may be None.

    Kept for callers that want the headline number before a molecule is known.
    Per-molecule intervals should come from conformal_quantile() below, which
    honours a per-charge-class quantile when the model carries one.
    """
    conf = metadata.get("confidence")
    if conf is not None:
        return conf.get("conformal_quantile_90"), conf.get("domain_threshold")
    intervals = metadata.get("conformal_intervals", {})
    return intervals.get("q90"), None


def conformal_quantile(metadata, charge_class=None, level=90):
    """Return (quantile, source).

    Models saved with 'conformal_by_class' carry one quantile per charge class.
    A single pooled quantile is wrong whenever the classes have different error
    scales: for dipole the pooled q90 covers ~82% of anions and ~95% of neutrals,
    so an anion's interval comes out roughly 40% too tight.
    """
    conf = metadata.get("confidence") or {}
    by_class = conf.get("conformal_by_class") or {}
    if by_class and charge_class is not None:
        for key, quantiles in by_class.items():
            if str(key).lower() == str(charge_class).lower():
                q = (quantiles or {}).get(f"q{level}")
                if q is not None:
                    return float(q), f"per-class ({key})"
    q = conf.get(f"conformal_quantile_{level}")
    if q is None:
        q = (metadata.get("conformal_intervals") or {}).get(f"q{level}")
    return (float(q) if q is not None else None), "pooled"


# ============================================================================
# CHARGE CLASS NOTE
# ============================================================================
# These models train on main_table's `charge_class`, which is derived from the
# structure's RDKit formal charge -- not from `protonation_state`, which records
# the charge the QM job ran at and disagrees with the structure on ~32% of rows.
# So the training-time and inference-time definitions now agree.
#
# What does NOT agree automatically is the spelling: charge_class is capitalized
# ('Anionic', 'Neutral') and protonation_from_smiles returns lowercase. The
# encoders are built with handle_unknown='ignore', so passing 'anionic' to an
# encoder fitted on 'Anionic' does not raise -- it quietly returns an all-zero
# block and the model predicts with its charge feature switched off. Everything
# below matches against the encoder's own categories rather than assuming a case.

def protonation_from_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    charge = Chem.GetFormalCharge(mol)
    if charge < 0:
        return "anionic"
    if charge > 0:
        return "cationic"
    return "neutral"


def formal_charge(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return None if mol is None else Chem.GetFormalCharge(mol)


def charge_encoder(encoders):
    """'charge_class' is the current key; 'protonation' is the older alias."""
    return encoders.get("charge_class") or encoders.get("protonation")


def match_category(value, encoder):
    """Return `value` as the encoder spells it, or unchanged if genuinely untrained."""
    try:
        categories = list(encoder.categories_[0])
    except (AttributeError, IndexError):
        return value
    for category in categories:
        if str(category).lower() == str(value).lower():
            return category
    return value


def category_known(value, encoder):
    try:
        categories = list(encoder.categories_[0])
    except (AttributeError, IndexError):
        return True
    return any(str(c).lower() == str(value).lower() for c in categories)


# ============================================================================
# FEATURES
# ============================================================================

def compute_scalars(smiles):
    """mw, fluorination_ratio, n_F, n_CF3, n_CF2 -- matching main_table."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")

    n_f = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "F")
    n_h_on_c = sum(a.GetTotalNumHs(includeNeighbors=True)
                   for a in mol.GetAtoms() if a.GetSymbol() == "C")
    denom = n_f + n_h_on_c

    n_cf3 = n_cf2 = 0
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "C":
            continue
        f_count = sum(1 for nb in atom.GetNeighbors() if nb.GetSymbol() == "F")
        if f_count == 3:
            n_cf3 += 1
        elif f_count == 2:
            n_cf2 += 1

    return {
        "mw": float(Descriptors.MolWt(mol)),
        "fluorination_ratio": float(n_f / denom) if denom else 0.0,
        "n_F": float(n_f),
        "n_CF3": float(n_cf3),
        "n_CF2": float(n_cf2),
    }


def build_descriptor_block(smiles, descriptor_cols, descriptor_medians=None):
    """RDKit 2D descriptors in exactly `descriptor_cols` order.

    Driven by the column names saved with the model, so there is no descriptor
    dictionary here to drift out of step with the training notebook. Anything that
    fails, is missing, or is non-finite is filled from the saved dev-set medians.
    """
    descriptor_cols = list(descriptor_cols)
    medians = descriptor_medians or {}
    mol = Chem.MolFromSmiles(smiles) if smiles else None

    values = {}
    if mol is not None:
        calc = getattr(Descriptors, "CalcMolDescriptors", None)
        if calc is not None:
            try:
                values = dict(calc(mol))
            except Exception:
                values = {}
        if not values:
            for name, fn in Descriptors._descList:
                try:
                    values[name] = fn(mol)
                except Exception:
                    values[name] = np.nan

    out = np.empty(len(descriptor_cols), dtype=float)
    for i, name in enumerate(descriptor_cols):
        try:
            v = float(values.get(name, np.nan))
        except (TypeError, ValueError):
            v = np.nan
        if not np.isfinite(v):
            try:
                v = float(medians.get(name, 0.0))
            except (TypeError, ValueError):
                v = 0.0
            if not np.isfinite(v):
                v = 0.0
        out[i] = v
    return out


def smiles_to_fp_array(smiles, radius=FP_RADIUS, n_bits=FP_BITS):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return np.zeros(n_bits)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))


def get_feature_order(metadata, encoders=None, use_scalars=None):
    """The model's own block order, or a reconstruction of it for older metadata."""
    order = (metadata.get("training_info", {}) or {}).get("feature_order")
    if order:
        return list(order)
    order = ["fingerprint", "solvent", "charge_class"]
    if use_scalars:
        order.append("scalars")
    return order


def infer_use_scalars(model, encoders, metadata=None):
    """Whether this model carries the scalar block.

    Reads feature_order when the metadata has it; otherwise falls back to matching
    the model's input width, which is all the older artifacts allow. Returns None
    if the model does not expose n_features_in_.
    """
    if metadata is not None:
        order = (metadata.get("training_info", {}) or {}).get("feature_order")
        if order:
            return "scalars" in order

    chg = charge_encoder(encoders)
    n_flags = (len(encoders["solvent"].categories_[0])
               + (len(chg.categories_[0]) if chg is not None else 0))
    base = FP_BITS + n_flags
    n_in = getattr(model, "n_features_in_", None)
    if n_in is None:
        return None
    if n_in == base:
        return False
    n_scalars = len(encoders.get("scalar_cols") or SCALAR_ORDER)
    if n_in == base + n_scalars:
        return True
    raise ValueError(
        f"Model expects {n_in} features; this layout implies {base} (no scalars) "
        f"or {base + n_scalars} (with scalars). If this model carries a descriptor "
        f"block, its metadata needs a training_info.feature_order listing it."
    )


def build_feature_vector(smiles, solvent, encoders, use_scalars, metadata=None):
    """Assemble the row in the model's own block order.

    Returns (row_2d, protonation_state). `use_scalars` is only consulted when the
    metadata carries no feature_order.
    """
    protonation = protonation_from_smiles(smiles)
    if protonation is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")

    metadata = metadata or {}
    order = get_feature_order(metadata, encoders, use_scalars)
    chg = charge_encoder(encoders)

    blocks = []
    for name in order:
        if name == "fingerprint":
            blocks.append(np.asarray(smiles_to_fp_array(smiles), dtype=float))
        elif name == "solvent":
            value = match_category(solvent, encoders["solvent"])
            blocks.append(encoders["solvent"].transform([[value]]).flatten().astype(float))
        elif name in ("charge_class", "protonation"):
            if chg is None:
                raise KeyError("no charge_class/protonation encoder saved with this model")
            value = match_category(protonation, chg)
            blocks.append(chg.transform([[value]]).flatten().astype(float))
        elif name == "scalars":
            cols = list(encoders.get("scalar_cols") or SCALAR_ORDER)
            s = compute_scalars(smiles)
            if all(c in s for c in cols):
                blocks.append(np.array([s[c] for c in cols], dtype=float))
            else:
                blocks.append(build_descriptor_block(
                    smiles, cols, encoders.get("descriptor_medians")))
        elif name == "descriptors":
            cols = encoders.get("descriptor_cols")
            if not cols:
                raise KeyError(
                    "feature_order asks for 'descriptors' but the encoders carry no "
                    "'descriptor_cols'. Re-save the model from the training notebook.")
            blocks.append(build_descriptor_block(
                smiles, cols, encoders.get("descriptor_medians")))
        else:
            raise ValueError(f"unknown feature block {name!r}")

    return np.hstack(blocks).reshape(1, -1), protonation


def build_query_bitvector(smiles, solvent, encoders, radius=FP_RADIUS, n_bits=FP_BITS):
    """
    AD vector: fingerprint + solvent flags + charge flags, in that order.
    Continuous blocks are deliberately excluded -- Tanimoto is a structural
    measure and descriptor values do not belong in a bit vector.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        bits = [0] * n_bits
    else:
        bits = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits).ToList()

    chg = charge_encoder(encoders)
    protonation = protonation_from_smiles(smiles) or "neutral"
    flags = np.hstack([
        encoders["solvent"].transform([[match_category(solvent, encoders["solvent"])]]).flatten(),
        chg.transform([[match_category(protonation, chg)]]).flatten(),
    ])
    bits = bits + [int(round(b)) for b in flags]
    return CreateFromBitString("".join(str(b) for b in bits))


# ============================================================================
# PREDICTION
# ============================================================================

def check_applicability_domain(smiles, solvent, encoders, training_fps, threshold, top_k=5):
    query_fp = build_query_bitvector(smiles, solvent, encoders)
    sims = DataStructs.BulkTanimotoSimilarity(query_fp, training_fps)
    score = float(np.mean(sorted(sims, reverse=True)[:top_k]))
    return score, bool(score >= threshold)


def predict_with_confidence(smiles, solvent, model, encoders, training_fps, metadata,
                            use_scalars=None):
    """
    Predict one solvent-specific property with a 90% interval and, when the
    artifacts exist, an applicability-domain flag.

    The interval is the per-charge-class conformal quantile when the model carries
    one, and the pooled quantile otherwise; `conformal_90_source` says which.
    ad_score / in_domain are None when the model was saved without training_fps.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")

    X, protonation = build_feature_vector(smiles, solvent, encoders, use_scalars, metadata)

    expected = getattr(model, "n_features_in_", None)
    if expected is not None and X.shape[1] != expected:
        raise ValueError(
            f"{metadata.get('target')}: built {X.shape[1]} features but the model expects "
            f"{expected}. feature_order is {get_feature_order(metadata, encoders, use_scalars)}; "
            f"check that encoders, metadata and model came from the same training run.")

    prediction = float(model.predict(X)[0])

    chg = charge_encoder(encoders)
    charge_class = match_category(protonation, chg) if chg is not None else protonation
    conformal_90, conformal_source = conformal_quantile(metadata, charge_class, 90)
    if conformal_90 is None:
        raise KeyError(f"{metadata.get('target')}: metadata has no 90% conformal interval")
    _, domain_threshold = get_confidence(metadata)

    ad_score = in_domain = None
    if training_fps is not None and domain_threshold is not None:
        ad_score, in_domain = check_applicability_domain(
            smiles, solvent, encoders, training_fps, domain_threshold)

    known_solvents = solvent_options(encoders)
    return {
        "smiles": smiles,
        "solvent": solvent,
        "solvent_in_training": any(str(s).lower() == str(solvent).lower() for s in known_solvents),
        "protonation_state": protonation,
        "charge_class": charge_class,
        "charge_class_in_training": category_known(protonation, chg) if chg is not None else True,
        "formal_charge": formal_charge(smiles),
        "prediction": prediction,
        "conformal_90": float(conformal_90),
        "conformal_90_source": conformal_source,
        "lower_90": prediction - float(conformal_90),
        "upper_90": prediction + float(conformal_90),
        "ad_score": ad_score,
        "in_domain": in_domain,
        "domain_threshold": domain_threshold,
    }
