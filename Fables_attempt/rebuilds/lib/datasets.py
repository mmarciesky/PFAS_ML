"""Loaders for the 15 Tier-1 endpoint datasets, each returning the SHIPPED split where one exists."""
import os, csv, json, sys
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

OPERA = os.environ.get("OPERA_DIR", "/home/claude/dl/opera")
FANG  = os.environ.get("FANG_DIR",  "/home/claude/dl/adme")
NICE  = os.environ.get("NICEATM_DIR", "/mnt/user-data/uploads/ML/Fables_attempt/endpoint_data/T1_bio_acute_oral_LD50/data")
THY   = os.environ.get("THYROID_DIR", "/mnt/user-data/uploads/ML/Fables_attempt/endpoint_data/T1_bio_thyroid_in_vitro/data")
HODNE = os.environ.get("HODNE_DIR",  "/mnt/user-data/uploads/ML/Fables_attempt/endpoint_data/T1_env_radiative_efficiency_GWP/data")


def _iter_sdf(path, limit=None):
    cur, key, vals, n = {}, None, [], 0
    inprops = False
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n").rstrip("\r")
            if line.startswith("$$$$"):
                if key is not None: cur[key] = "\n".join(vals).strip()
                yield cur; n += 1
                if limit and n >= limit: return
                cur, key, vals, inprops = {}, None, [], False
                continue
            if line.startswith("> <") or (line.startswith(">") and "<" in line):
                if key is not None: cur[key] = "\n".join(vals).strip()
                key = line[line.index("<")+1:line.rindex(">")]; vals = []; inprops = True
                continue
            if inprops and key is not None:
                if line == "" and vals: continue
                vals.append(line)


def _frame(smiles, y, split, extra=None):
    d = dict(smiles=smiles, y=y, split=split)
    if extra: d.update(extra)
    df = pd.DataFrame(d)
    df = df[df.smiles.notna() & (df.smiles != "") & df.y.notna()].reset_index(drop=True)
    return df


def load(name, spec):
    """Returns a DataFrame with columns smiles, y, split ('train'/'test'/'none')."""
    L = spec["loader"]

    if L == "opera_sdf":
        smi, y, sp = [], [], []
        for r in _iter_sdf(os.path.join(OPERA, spec["path"])):
            s = (r.get("Canonical_QSARr") or "").strip()
            v = (r.get(spec["value"]) or "").strip()
            t = (r.get("Tr_1_Tst_0") or "").strip()
            if not s or v == "": continue
            try: fv = float(v)
            except ValueError: continue
            smi.append(s); y.append(fv)
            sp.append("train" if t == "1" else ("test" if t == "0" else "none"))
        return _frame(smi, y, sp)

    if L == "opera_csv":
        rows = list(csv.DictReader(open(os.path.join(OPERA, spec["path"]), errors="replace")))
        smi = [(r.get("Canonical_QSARr") or "").strip() for r in rows]
        y = [float(r[spec["value"]]) if (r.get(spec["value"]) or "").strip() else np.nan for r in rows]
        sc = spec.get("split_col", "tr_tst")
        sp = ["train" if (r.get(sc) or "").strip() == "1" else ("test" if (r.get(sc) or "").strip() == "0" else "none") for r in rows]
        return _frame(smi, y, sp)

    if L == "fang":
        out = []
        for part, tag in [("train", "train"), ("test", "test")]:
            p = os.path.join(FANG, "MPNN", f"{spec['stem']}_{part}.csv")
            rows = list(csv.DictReader(open(p, errors="replace")))
            sc = next(c for c in rows[0] if "smile" in c.lower())
            yc = [c for c in rows[0] if c != sc and c.lower() not in ("id", "internal_id", "vendor", "vendor_id")][-1]
            for r in rows:
                v = (r.get(yc) or "").strip()
                if not v: continue
                try: out.append((r[sc].strip(), float(v), tag))
                except ValueError: pass
        return _frame([a for a, b, c in out], [b for a, b, c in out], [c for a, b, c in out])

    if L == "niceatm":
        out = []
        for fn, tag in [("NICEATM_TrainingSet_171127.sdf", "train"), ("NICEATM_ValidationSet.sdf", "test")]:
            for r in _iter_sdf(os.path.join(NICE, fn)):
                s = (r.get("Canonical_QSARr") or "").strip()
                v = (r.get("LD50_mgkg") or "").strip()
                if not s or not v: continue
                try: fv = float(v)
                except ValueError: continue
                if fv <= 0: continue
                out.append((s, float(np.log10(fv)), tag))     # CATMoS models log10 mg/kg
        return _frame([a for a, b, c in out], [b for a, b, c in out], [c for a, b, c in out])

    if L == "thyroid":
        import openpyxl
        # Degitz carries CASRN, so it can be resolved from the on-disk CAS tables.
        # Evangelista carries names only and is left for a later resolution pass.
        wb = openpyxl.load_workbook(os.path.join(THY, "Degitz2024_Thyroid_PFAS_screening.xlsx"),
                                    read_only=True, data_only=True)
        rows = []
        for sh in ["Single Concentration", "Concentration Response"]:
            ws = wb[sh]
            hdr = [c for c in next(ws.iter_rows(min_row=1, max_row=1, values_only=True))]
            for r in ws.iter_rows(min_row=2, values_only=True):
                d = dict(zip(hdr, r))
                rows.append(d)
        wb.close()
        df = pd.DataFrame(rows)
        # one row per (CASRN, enzyme): median % activity at the highest concentration tested
        df["val"] = pd.to_numeric(df.get("Median % Activity"), errors="coerce")
        df = df[df.val.notna() & df.CASRN.notna()]
        agg = (df.sort_values("Conc").groupby(["CASRN", "enzyme"], as_index=False)
                 .agg(y=("val", "last")))
        tgt = spec.get("enzyme", "hTTR")
        agg = agg[agg.enzyme == tgt].reset_index(drop=True)
        cmap = cas_to_smiles_map()
        agg["smiles"] = [cmap.get(str(c).strip()) for c in agg.CASRN]
        agg["split"] = "none"
        return agg[agg.smiles.notna()].reset_index(drop=True)[["smiles", "y", "split", "CASRN"]]

    if L == "hodnebrog":
        raw = list(csv.DictReader(open(os.path.join(HODNE, "Hodnebrog2020_TableS1.csv"),
                                       errors="replace"), delimiter=";"))
        fam, out = None, []
        for r in raw:
            cas = (r.get("CASRN") or "").strip()
            name = (r.get("Name") or "").strip()
            re_v = (r.get("RE (W m-2 ppb-1)") or "").strip()
            if not cas and name and not re_v:
                fam = name                      # a section-divider row
                continue
            if not cas or not re_v:
                continue
            try: y = float(re_v)
            except ValueError: continue
            out.append(dict(CASRN=cas, name=name, y=y, family=fam))
        df = pd.DataFrame(out)
        cmap = cas_to_smiles_map()
        df["smiles"] = [cmap.get(c) for c in df.CASRN]
        df["split"] = "none"
        return df[df.smiles.notna()].reset_index(drop=True)[["smiles", "y", "split", "CASRN", "family"]]

    if L == "vreact":
        raise NotImplementedError(
            "Vreact requires the Zenodo deposit 10.5281/zenodo.17141364 (CC BY 4.0, 1,795,113 B). "
            "Not yet downloaded - each download is Nate's to authorise.")

    raise ValueError(f"unknown loader {L}")


def cas_to_smiles_map():
    """CAS -> SMILES built from OPERA files already on disk. Used by the RE notebook."""
    import glob
    m = {}
    for f in glob.glob(os.path.join(OPERA, "*.csv")):
        try:
            for r in csv.DictReader(open(f, errors="replace")):
                c = (r.get("CASRN") or "").strip(); s = (r.get("Canonical_QSARr") or "").strip()
                if c and s and c not in m: m[c] = s
        except Exception: pass
    for f in glob.glob(os.path.join(OPERA, "*.sdf")):
        try:
            for r in _iter_sdf(f):
                c = (r.get("CASRN") or r.get("CAS") or "").strip()
                s = (r.get("Canonical_QSARr") or "").strip()
                if c and s and c not in m: m[c] = s
        except Exception: pass
    return m
