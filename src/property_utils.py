"""
Property Prediction Utility Functions

Generalized version of bde_utils.py's prediction + applicability-domain
pattern, adapted for whole-molecule property models (oxidation potential,
reduction potential, and any other model saved in the four-file layout).

The feature vector is assembled from metadata['training_info']['feature_order']
rather than being hardcoded, so a model that carries an RDKit descriptor block
loads here without a code change. Supported block names:

    'fingerprint'   Morgan bits (radius 2, 2048) from the canonical SMILES
    'solvent'       one-hot from encoders['solvent']      (pass solvent=...)
    'charge_class'  one-hot from encoders['charge_class'] (alias: 'protonation')
    'descriptors'   RDKit 2D descriptors named by encoders['descriptor_cols'],
                    non-finite entries filled from encoders['descriptor_medians']
    'scalars'       named by encoders['scalar_cols'], computed as RDKit descriptors

Older metadata without 'feature_order' falls back to fingerprint + charge_class,
which is what the v3 redox models use.
"""

import pickle
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors
from rdkit.DataStructs import CreateFromBitString

FP_RADIUS = 2
FP_BITS = 2048

# Block names that are categorical one-hots. These go into the applicability-domain
# bit vector; continuous blocks deliberately do not -- Tanimoto is a structural
# measure and a descriptor value has no business in a bit vector.
_FLAG_BLOCKS = ("solvent", "charge_class", "protonation")


def smiles_to_fp(smiles, radius=FP_RADIUS, n_bits=FP_BITS):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))


def canonicalize_smiles(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol) if mol is not None else None
    except Exception:
        return None


def get_protonation_state(smiles):
    """Derived from RDKit formal charge -- same logic used when main_table.csv was built."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 'invalid'
    charge = Chem.GetFormalCharge(mol)
    if charge < 0:
        return 'anionic'
    if charge > 0:
        return 'cationic'
    return 'neutral'


# ============================================================================
# CATEGORY MATCHING
# ============================================================================
# The notebook trains on main_table's `charge_class`, whose values are capitalized
# ('Anionic', 'Neutral'). get_protonation_state returns lowercase. The encoders are
# built with handle_unknown='ignore', so feeding 'anionic' into an encoder fitted on
# 'Anionic' does NOT raise -- it silently returns an all-zero block, and the model
# then predicts with its charge feature switched off for every molecule. Match
# against the encoder's own categories instead of assuming either spelling.

def match_category(value, encoder):
    """Return `value` as the encoder spells it, or the value unchanged if it is
    genuinely not a trained category."""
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


def _charge_encoder(encoders):
    """'charge_class' is the current key; 'protonation' is the older alias."""
    return encoders.get('charge_class') or encoders.get('protonation')


# ============================================================================
# DESCRIPTOR BLOCK
# ============================================================================
# Driven entirely by the column names saved with the model, so there is no
# descriptor dictionary here to drift out of step with the training notebook.

def build_descriptor_block(smiles, descriptor_cols, descriptor_medians=None):
    """RDKit 2D descriptors in exactly `descriptor_cols` order.

    Any descriptor that fails, is missing, or comes back non-finite is filled from
    `descriptor_medians` -- the dev-set medians saved at training time -- and from
    0.0 only if no median was saved for it.
    """
    descriptor_cols = list(descriptor_cols)
    medians = descriptor_medians or {}
    mol = Chem.MolFromSmiles(smiles) if smiles else None

    values = {}
    if mol is not None:
        calc = getattr(Descriptors, 'CalcMolDescriptors', None)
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


# ============================================================================
# FEATURE ASSEMBLY
# ============================================================================

def get_feature_order(metadata, encoders=None):
    order = (metadata.get('training_info', {}) or {}).get('feature_order')
    if order:
        return list(order)
    return ['fingerprint', 'charge_class']


def build_feature_blocks(canonical_smiles, encoders, metadata, solvent=None,
                         radius=FP_RADIUS, n_bits=FP_BITS):
    """Returns (feature_row, flag_vector, info).

    feature_row  1-D float array in the model's own block order
    flag_vector  the categorical one-hots only, for the applicability domain
    info         what was derived on the way (charge class, whether it was known)
    """
    order = get_feature_order(metadata, encoders)
    charge_enc = _charge_encoder(encoders)

    proto = get_protonation_state(canonical_smiles)
    charge_value = match_category(proto, charge_enc) if charge_enc is not None else proto
    charge_known = category_known(proto, charge_enc) if charge_enc is not None else True

    solvent_value, solvent_known = None, True
    if 'solvent' in order:
        if solvent is None:
            raise ValueError(
                f"{metadata.get('target')}: this model's feature_order includes "
                f"'solvent', so a solvent must be supplied.")
        solvent_value = match_category(solvent, encoders['solvent'])
        solvent_known = category_known(solvent, encoders['solvent'])

    blocks, flags = [], []
    for name in order:
        if name == 'fingerprint':
            blocks.append(np.asarray(smiles_to_fp(canonical_smiles, radius, n_bits), dtype=float))
        elif name == 'solvent':
            b = encoders['solvent'].transform([[solvent_value]]).flatten().astype(float)
            blocks.append(b)
            flags.append(b)
        elif name in ('charge_class', 'protonation'):
            if charge_enc is None:
                raise KeyError(f"{metadata.get('target')}: no charge_class/protonation encoder saved")
            b = charge_enc.transform([[charge_value]]).flatten().astype(float)
            blocks.append(b)
            flags.append(b)
        elif name == 'descriptors':
            cols = encoders.get('descriptor_cols')
            if not cols:
                raise KeyError(
                    f"{metadata.get('target')}: feature_order asks for 'descriptors' but "
                    f"encoders has no 'descriptor_cols'. Re-save the model from the notebook.")
            blocks.append(build_descriptor_block(
                canonical_smiles, cols, encoders.get('descriptor_medians')))
        elif name == 'scalars':
            cols = encoders.get('scalar_cols') or []
            blocks.append(build_descriptor_block(
                canonical_smiles, cols, encoders.get('descriptor_medians')))
        else:
            raise ValueError(f"{metadata.get('target')}: unknown feature block {name!r}")

    row = np.hstack(blocks) if blocks else np.array([])
    flag_vector = np.hstack(flags) if flags else np.array([])
    info = {
        'protonation_state': proto,
        'charge_class': charge_value,
        'charge_class_in_training': charge_known,
        'solvent': solvent_value,
        'solvent_in_training': solvent_known,
        'feature_order': order,
    }
    return row, flag_vector, info


def check_feature_width(row, model, metadata):
    """Fail loudly and usefully rather than letting the model raise on shape."""
    expected = getattr(model, 'n_features_in_', None)
    if expected is not None and len(row) != expected:
        raise ValueError(
            f"{metadata.get('target')}: built {len(row)} features but the model expects "
            f"{expected}. feature_order is {get_feature_order(metadata)}; check that the "
            f"encoders and metadata came from the same training run as the model.")


# ============================================================================
# CONFORMAL INTERVALS
# ============================================================================

def conformal_quantile(metadata, charge_class=None, level=90):
    """Return (quantile, source).

    Models saved with 'conformal_by_class' carry one quantile per charge class.
    A single pooled quantile is wrong whenever the classes have different error
    scales -- for dipole the pooled q90 covers ~82% of anions and ~95% of
    neutrals, so an anion's interval is reported ~40% too tight.
    """
    conf = metadata.get('confidence') or {}
    by_class = conf.get('conformal_by_class') or {}
    if by_class and charge_class is not None:
        for key, quantiles in by_class.items():
            if str(key).lower() == str(charge_class).lower():
                q = (quantiles or {}).get(f'q{level}')
                if q is not None:
                    return float(q), f'per-class ({key})'
    q = conf.get(f'conformal_quantile_{level}')
    if q is None:
        q = (metadata.get('conformal_intervals') or {}).get(f'q{level}')
    return (float(q) if q is not None else None), 'pooled'


# ============================================================================
# APPLICABILITY DOMAIN
# ============================================================================

def build_query_bitvector(smiles, extra_flags, radius=FP_RADIUS, n_bits=FP_BITS):
    """Fingerprint bits + categorical flag bits appended -- must match training order exactly."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        bits = [0] * n_bits
    else:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        bits = fp.ToList()
    bits = bits + [int(round(b)) for b in extra_flags]
    return CreateFromBitString("".join(str(b) for b in bits))


def check_applicability_domain(smiles, extra_flags, training_fps, threshold,
                               radius=FP_RADIUS, n_bits=FP_BITS):
    query_fp = build_query_bitvector(smiles, extra_flags, radius, n_bits)
    sims = DataStructs.BulkTanimotoSimilarity(query_fp, training_fps)
    top5 = sorted(sims, reverse=True)[:5]
    mean_score = float(np.mean(top5))
    return mean_score, bool(mean_score >= threshold)


# ============================================================================
# LOADING / PREDICTION
# ============================================================================

def load_property_model(prefix, model_dir='.'):
    """
    Loads {prefix}_model.pkl, {prefix}_encoders.pkl, {prefix}_training_fps.pkl,
    {prefix}_metadata.json -- the same four-file layout used for the BDE model,
    just with encoders stored as a dict (e.g. {'charge_class': encoder}) instead
    of a single solvent encoder, since these targets have different flags.
    """
    model_dir = Path(model_dir)
    try:
        with open(model_dir / f"{prefix}_model.pkl", 'rb') as f:
            model = pickle.load(f)
        with open(model_dir / f"{prefix}_encoders.pkl", 'rb') as f:
            encoders = pickle.load(f)
        with open(model_dir / f"{prefix}_training_fps.pkl", 'rb') as f:
            training_fps = pickle.load(f)
        with open(model_dir / f"{prefix}_metadata.json") as f:
            metadata = json.load(f)
        return model, encoders, training_fps, metadata
    except FileNotFoundError:
        print(f"ERROR: model files not found for prefix '{prefix}' in '{model_dir}/'")
        raise


def predict_with_confidence(smiles, model, encoders, training_fps, metadata,
                            radius=FP_RADIUS, n_bits=FP_BITS, solvent=None):
    """
    Full prediction + conformal interval + applicability domain check for one SMILES.
    Charge class is derived automatically from the input structure -- not something
    the user needs to specify. `solvent` is only needed for models whose
    feature_order includes a solvent block.
    """
    canon = canonicalize_smiles(smiles)
    if canon is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")

    row, flags, info = build_feature_blocks(
        canon, encoders, metadata, solvent=solvent, radius=radius, n_bits=n_bits)
    check_feature_width(row, model, metadata)
    pred = float(model.predict(row.reshape(1, -1))[0])

    q90, q90_source = conformal_quantile(metadata, info['charge_class'], 90)
    if q90 is None:
        raise KeyError(f"{metadata.get('target')}: metadata has no 90% conformal interval")

    threshold = (metadata.get('confidence') or {}).get('domain_threshold')
    ad_score = in_domain = None
    if training_fps is not None and threshold is not None:
        ad_score, in_domain = check_applicability_domain(
            canon, flags, training_fps, threshold, radius, n_bits)

    return {
        'prediction': pred,
        'lower_90': pred - q90,
        'upper_90': pred + q90,
        'conformal_90': q90,
        'conformal_90_source': q90_source,
        'protonation_state': info['protonation_state'],
        'charge_class': info['charge_class'],
        'charge_class_in_training': info['charge_class_in_training'],
        'solvent': info['solvent'],
        'solvent_in_training': info['solvent_in_training'],
        'canonical_smiles': canon,
        'ad_score': ad_score,
        'in_domain': in_domain,
    }
