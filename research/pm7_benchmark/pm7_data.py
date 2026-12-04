"""
pm7_data.py -- load Nate's multi-method quantum table and build PAIRED
semiempirical-vs-DFT property tables.

Everything here is MEASURED from
    C:\\Users\\nateb\\Documents\\ML\\Data\\Neutral_table_full.csv
    C:\\Users\\nateb\\Documents\\ML\\Data\\Enthalpy_Neutral_BDE_table.csv
Nothing in this module is simulated, estimated or taken from the literature.

Reference level  : omega-B97X-V / def2-TZVPD with SMD solvation
                   (range-separated hybrid meta-GGA). Basis set and solvent
                   model confirmed by Nate. Note that ML\\README.md contradicts
                   itself on TZVP versus TZVPD; TZVPD is the correct one.
Test methods     : pm7, GFN2-xTB (the two entries in Method_Category
                   "Semi-emperical" -- the file's own spelling)

A warning about the reference name: the file stores a real Greek omega, encoded
as UTF-8. Read it as cp1252 and the name degrades to "?B97X-V". Read it as UTF-8
and match the exact string, because the table also holds omega-B97X-2,
omega-B97M-V and omega-B97X-D3, which are different methods that a loose match
would sweep up.

Units, established by inspection rather than assumption
-------------------------------------------------------
H2O carries 'Dipole Moment' 1.8703 against an experimental 1.85 D, and CH4
carries 'Single Point' -40.5154, which is a Hartree total energy. So the file
stores dipoles in Debye and every energy-like column in Hartree. The curated
sibling file main_table.csv names its columns dipole_moment_debye,
enthalpy_Eh and homo_lumo_gap_eV, which agrees.

Which properties can honestly be compared
-----------------------------------------
A total energy cannot be compared across methods. PM7's "energy" is a
semiempirical heat of formation and omega-B97X-V's is an all-electron total
energy; they have different zeros, and the gap between them grows with the
number of core electrons. Their difference is not an error, it is a convention.
So 'Single Point', 'Enthalpy' and 'Gibbs Free Energy' are NOT compared as
absolutes. They are used only to build bond dissociation energies, which are
energy DIFFERENCES and so are method-comparable.

Dropped, with the reason stated:
  HOMO-LUMO        only ~65 paired molecules, and the column is a string that
                   is sometimes a scalar and sometimes an (alpha, beta) tuple.
                   Too thin and too messy to carry a claim.
  EA, IP adiabatic zero pm7 rows. Nothing to compare.
"""
import os
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DATA = os.environ.get("PM7_DATA_DIR", r"C:\Users\nateb\Documents\ML\Data")
NEUTRAL = os.path.join(DATA, "Neutral_table_full.csv")
BDE_REF = os.path.join(DATA, "Enthalpy_Neutral_BDE_table.csv")

REFERENCE = "\u03c9B97X-V"          # the omega is a real Greek character in the file
REFERENCE_LEVEL = "ωB97X-V/def2-TZVPD, SMD solvation"
SEMIEMPIRICAL = ["pm7", "GFN2-xTB"]

HARTREE_KCAL = 627.509474
HARTREE_EV = 27.211386

# name -> (column, factor, unit).  factor converts the stored value to `unit`.
SCALAR_PROPS = {
    "dipole":  ("Dipole Moment", 1.0,           "D"),
    "ip_vert": ("IP vertical",   HARTREE_EV,    "eV"),
    "ea_vert": ("EA vertical",   HARTREE_EV,    "eV"),
    "zpe":     ("ZPE",           HARTREE_KCAL,  "kcal/mol"),
    "entropy": ("Entropy",       HARTREE_KCAL,  "kcal/mol"),
}

PRETTY = {
    "dipole":  "Dipole moment",
    "ip_vert": "Vertical ionisation potential",
    "ea_vert": "Vertical electron affinity",
    "zpe":     "Zero-point energy",
    "entropy": "Entropy term",
    "bde":     "Bond dissociation energy",
}


# --------------------------------------------------------------- identity keys

def canon_radical(smi):
    """Canonical SMILES that survives radicals and explicit hydrogens.

    The fragment SMILES in the BDE table are written with explicit hydrogens
    and unpaired electrons ('[H][C]([H])[H]'). RDKit's ordinary parser either
    refuses them or quietly repairs the valence, which would silently join a
    radical to its closed-shell namesake. Parsing without sanitisation and then
    sanitising everything EXCEPT the property/valence pass keeps the radical
    intact, which is what makes the lookup below trustworthy.
    """
    if not isinstance(smi, str) or not smi.strip():
        return None
    m = Chem.MolFromSmiles(smi, sanitize=False)
    if m is None:
        return None
    try:
        m.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m, Chem.SanitizeFlags.SANITIZE_ALL
                         ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
                         catchErrors=True)
        return Chem.MolToSmiles(Chem.RemoveHs(m, sanitize=False))
    except Exception:
        return None


def fluorine_counts(smi):
    """n_F, heavy-atom count and fluorination fraction, straight from the SMILES.

    Derived here rather than read from a column so that the fluorination axis in
    Part 2 cannot inherit a mistake from somewhere else in the pipeline.
    """
    m = Chem.MolFromSmiles(smi, sanitize=False) if isinstance(smi, str) else None
    if m is None:
        return (np.nan, np.nan, np.nan)
    try:
        m.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    nF = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 9)
    heavy = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)
    return (nF, heavy, nF / heavy if heavy else np.nan)


# --------------------------------------------------------------------- loading

_CACHE = {}


def load_neutral():
    if "neutral" not in _CACHE:
        # encoding stated explicitly: read as cp1252 the omega in the reference
        # method's name degrades to a '?' and the match below silently fails
        df = pd.read_csv(NEUTRAL, low_memory=False, encoding="utf-8")
        df["key"] = [canon_radical(s) for s in df["SMILES"]]
        _CACHE["neutral"] = df
    return _CACHE["neutral"]


def method_rows(method):
    df = load_neutral()
    return df[df.Method_Name == method].copy()


def _collapse(sub, col):
    """One value per molecule: the median over repeated rows.

    A handful of molecules appear more than once per method (289 pm7 rows cover
    285 distinct structures), presumably re-runs or alternative starting
    geometries. Taking the median rather than the first row means the choice of
    row cannot be blamed for the answer.
    """
    s = sub.dropna(subset=["key"])
    g = s.groupby("key")[col]
    return pd.DataFrame({"value": g.median(), "n_rows": g.size()})


def paired_scalar(prop, method, reference=REFERENCE):
    """Paired reference-vs-method values for one scalar property.

    Returns a DataFrame with one row per molecule present in BOTH methods and
    carrying a finite value for this property in both: columns ref, test, nF,
    heavy, frac_F, in the unit named in SCALAR_PROPS.
    """
    col, factor, unit = SCALAR_PROPS[prop]
    a = _collapse(method_rows(reference), col)
    b = _collapse(method_rows(method), col)
    j = a.join(b, how="inner", lsuffix="_ref", rsuffix="_test")
    j = j.rename(columns={"value_ref": "ref", "value_test": "test"})
    j = j[np.isfinite(j.ref) & np.isfinite(j.test)]
    j["ref"] = j.ref * factor
    j["test"] = j.test * factor
    fc = [fluorine_counts(k) for k in j.index]
    j["nF"] = [x[0] for x in fc]
    j["heavy"] = [x[1] for x in fc]
    j["frac_F"] = [x[2] for x in fc]
    j["unit"] = unit
    j["prop"] = prop
    j["method"] = method
    return j.reset_index().rename(columns={"key": "smiles"})


# ------------------------------------------------------------------------ BDE

def enthalpy_lookup(method):
    """canonical SMILES -> enthalpy in Hartree, median over repeated rows."""
    t = _collapse(method_rows(method), "Enthalpy")
    return t.value.dropna().to_dict()


def paired_bde(method, reference=REFERENCE):
    """Paired reference-vs-method bond dissociation energies, in kcal/mol.

    BDE = H(fragment 1) + H(fragment 2) - H(parent), over the bond list in
    Enthalpy_Neutral_BDE_table.csv.

    Both sides are rebuilt the SAME way from the SAME enthalpy columns, so any
    quirk of this reconstruction -- the thermal-correction convention, the
    treatment of repeated rows -- cancels in the comparison. The file's own
    BDE_wB97X-V column is kept only as a provenance check, reported by
    bde_reconstruction_check() below, and is never the quantity compared.
    """
    bonds = pd.read_csv(BDE_REF, low_memory=False)
    Href = enthalpy_lookup(reference)
    Htest = enthalpy_lookup(method)
    rows = []
    for _, r in bonds.iterrows():
        kp = canon_radical(r.Parent_SMILES)
        k1 = canon_radical(r.Frag1_SMILES)
        k2 = canon_radical(r.Frag2_SMILES)
        if None in (kp, k1, k2):
            continue
        got = {}
        for tag, H in (("ref", Href), ("test", Htest)):
            if kp in H and k1 in H and k2 in H:
                got[tag] = (H[k1] + H[k2] - H[kp]) * HARTREE_KCAL
        if "ref" not in got or "test" not in got:
            continue
        nF, heavy, frac = fluorine_counts(r.Parent_SMILES)
        rows.append(dict(smiles=kp, bond_index=r.Bond_Index,
                         frag1=k1, frag2=k2,
                         ref=got["ref"], test=got["test"],
                         stored_ref=r["BDE_wB97X-V"],
                         nF=nF, heavy=heavy, frac_F=frac,
                         unit="kcal/mol", prop="bde", method=method))
    return pd.DataFrame(rows)


def bde_reconstruction_check(reference=REFERENCE):
    """How well does rebuilding the reference BDE reproduce the stored column?

    This is a check on the JOIN, not on the physics. A tight agreement means the
    SMILES keys are finding the right rows. A systematic offset is expected and
    harmless, because the comparison in paired_bde() is reference-rebuilt
    against method-rebuilt and the offset cancels.
    """
    bonds = pd.read_csv(BDE_REF, low_memory=False)
    H = enthalpy_lookup(reference)
    d, n_ok = [], 0
    for _, r in bonds.iterrows():
        ks = [canon_radical(x) for x in
              (r.Parent_SMILES, r.Frag1_SMILES, r.Frag2_SMILES)]
        if any(k is None or k not in H for k in ks):
            continue
        n_ok += 1
        calc = (H[ks[1]] + H[ks[2]] - H[ks[0]]) * HARTREE_KCAL
        d.append(calc - r["BDE_wB97X-V"])
    d = np.asarray(d, float)
    return dict(n_bonds_total=int(len(bonds)), n_reconstructed=int(n_ok),
                mean_offset_kcal=float(d.mean()), sd_kcal=float(d.std(ddof=1)),
                max_abs_kcal=float(np.abs(d).max()))


def all_paired(method):
    """Every comparable property for one semiempirical method, stacked."""
    out = []
    for p in SCALAR_PROPS:
        t = paired_scalar(p, method)
        if len(t) >= 20:
            out.append(t[["smiles", "prop", "method", "ref", "test",
                          "nF", "heavy", "frac_F", "unit"]])
    b = paired_bde(method)
    if len(b) >= 20:
        out.append(b[["smiles", "prop", "method", "ref", "test",
                      "nF", "heavy", "frac_F", "unit"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
