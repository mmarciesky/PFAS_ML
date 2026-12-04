"""
pending_server_check.py -- the extension that runs when the rest of the PM7
output is fetched from the other server.

NOTHING in this file has been run against real data. It prints a message and
stops when the file is absent, which is the state it is in today. It does not
fabricate, estimate or stand in for a result.

What it will do when the file appears
-------------------------------------
Drop a CSV at the path below. It needs a SMILES or InChIKey column and one
column per property, in the same units as Neutral_table_full.csv (dipole in
Debye, energies in Hartree). Then:

  1. join it to the omega-B97X-V reference on InChIKey, falling back to the
     radical-aware canonical SMILES used everywhere else here;
  2. recompute, per property, exactly the numbers Part 1 reports -- R2, raw
     scatter, and the scatter left after the best affine correction;
  3. print those beside the numbers measured on the local overlap, so that any
     difference between the two sets is visible rather than assumed away;
  4. re-mark the tolerance plot with the new scatter.

Nothing about the conclusion is assumed in advance. If the wider set shows a
TIGHTER scatter than the local overlap, that weakens the claim, and this script
will say so in as many words.
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# >>> put the retrieved file here <<<
SERVER_PM7 = os.environ.get(
    "PM7_SERVER_FILE", os.path.join(HERE, "incoming", "pm7_from_server.csv"))

# stored name -> (column in the incoming file, factor to the unit Part 1 uses)
EXPECTED = {
    "dipole":  ("Dipole Moment", 1.0),
    "ip_vert": ("IP vertical", 27.211386),
    "ea_vert": ("EA vertical", 27.211386),
    "zpe":     ("ZPE", 627.509474),
    "entropy": ("Entropy", 627.509474),
}


def run():
    if not os.path.exists(SERVER_PM7):
        print("NOT RUN. No file at:")
        print("   ", SERVER_PM7)
        print("This section is a placeholder for the direct test against the "
              "rest of the PM7 output, which is on another server and was not "
              "available when this notebook was executed.")
        print("Nothing below this line has been computed, and no number in "
              "this notebook depends on it.")
        return None

    import pm7_data as PD
    import semiempirical_error as SE

    inc = pd.read_csv(SERVER_PM7)
    print(f"loaded {len(inc)} rows from {os.path.basename(SERVER_PM7)}")

    key = None
    for cand in ("InChIKey", "Inchikey", "inchikey"):
        if cand in inc.columns:
            key = cand
            break
    ref = PD.method_rows(PD.REFERENCE).copy()
    if key is not None:
        from rdkit import Chem
        ref["jk"] = [Chem.MolToInchiKey(m) if m else None
                     for m in (Chem.MolFromSmiles(s) for s in ref.SMILES)]
        inc["jk"] = inc[key]
        how = "InChIKey"
    else:
        smic = next((c for c in inc.columns if "smile" in c.lower()), None)
        if smic is None:
            print("ERROR: the file has neither an InChIKey nor a SMILES column.")
            return None
        ref["jk"] = ref["key"]
        inc["jk"] = [PD.canon_radical(s) for s in inc[smic]]
        how = "canonical SMILES"
    print(f"joining on {how}")

    rows = []
    for prop, (col, factor) in EXPECTED.items():
        if col not in inc.columns:
            print(f"  {prop}: column {col!r} absent, skipped")
            continue
        rcol = PD.SCALAR_PROPS[prop][0]
        a = ref.dropna(subset=["jk"]).groupby("jk")[rcol].median() * factor
        b = inc.dropna(subset=["jk"]).groupby("jk")[col].median() * factor
        j = pd.DataFrame({"ref": a}).join(pd.DataFrame({"test": b}), how="inner")
        j = j[np.isfinite(j.ref) & np.isfinite(j.test)]
        if len(j) < 20:
            print(f"  {prop}: only {len(j)} paired molecules, too few to report")
            continue
        t = j.reset_index()
        t["prop"], t["method"], t["unit"] = prop, "pm7_server", PD.SCALAR_PROPS[prop][2]
        t["nF"] = np.nan
        rows.append(SE.summarise_property(t))
    if not rows:
        print("no property had enough paired molecules; nothing reported")
        return None

    NEW = pd.DataFrame(rows)
    OLD = pd.read_csv(os.path.join(HERE, "part1_semiempirical_error.csv"))
    OLD = OLD[OLD.method == "pm7"]
    cmp = NEW.merge(OLD, on="prop", suffixes=("_server", "_local"))
    print("\nserver set vs the local overlap, same statistic both sides:")
    print(cmp[["prop", "n_server", "resid_sd_affine_server",
               "n_local", "resid_sd_affine_local"]].round(4).to_string(index=False))
    for _, r in cmp.iterrows():
        if r.resid_sd_affine_server < 0.8 * r.resid_sd_affine_local:
            print(f"  NOTE: {r['prop']} is TIGHTER on the server set. That "
                  f"weakens the claim for this property and must be reported.")
    NEW.to_csv(os.path.join(HERE, "part1_server_check.csv"), index=False)
    print("\nwrote part1_server_check.csv")
    return NEW


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run()
