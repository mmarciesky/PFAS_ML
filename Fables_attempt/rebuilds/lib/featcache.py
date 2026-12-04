"""Cache the DFT feature block per endpoint so each notebook computes it once, ever."""
import os, hashlib
import pandas as pd
CACHE = os.environ.get("PFAS_FEAT_CACHE") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")

def _key(smiles):
    h = hashlib.sha256("\n".join(map(str, smiles)).encode()).hexdigest()[:16]
    return h

def get(smiles, tag):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f"{tag}_{_key(smiles)}.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    from pfas_dft_features import all_features
    df = all_features(smiles, with_bde=True, with_ad=True, verbose=False)
    df.to_parquet(p)
    return df
