"""
Stage 3: turn ECOTOX's identifiers into structures.

ECOTOX tells us a compound was tested and what the number was. It does not
tell us what the compound looks like. Without a structure there are no
features, so this step decides how much of that 946-compound pool is actually
reachable.

We resolve CAS numbers through PubChem. CAS is the right key here: ECOTOX's
names are registry names, long and inconsistently punctuated, and name lookup
fails on them often. CAS is exact.

Two things this step also buys us, beyond the SMILES themselves:

First, a *structure-based* fluorine count. Stage 2 matched on names and so
found 946 compounds; it will have missed every agrochemical that carries a CF3
behind a trade name --- fipronil, trifluralin, flufenacet. Once we have
structures we count fluorine atoms directly and learn how badly the name pass
undercounted.

Second, the fluorination profile. Nate's platform has to handle PFAS and their
replacements, and a replacement may carry a single fluorine. So the useful
question is not "how many PFAS are in here" but "how is this set spread across
the fluorination range". A set that is all C8 perfluoroalkyls teaches nothing
about a monofluorinated replacement.

Rate limit: PubChem asks for no more than five requests a second. We stay
under it. ~950 lookups runs in about four minutes.
"""

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")
BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
UA = {"User-Agent": "Mozilla/5.0 (research; PFAS endpoint survey)"}

chem = pd.read_csv(REPORTS / "11_ecotox_chemicals_flagged.csv", dtype=str)
good = pd.read_csv(REPORTS / "11_ecotox_organofluorine.csv", dtype=str,
                   usecols=["test_cas"])

# Only resolve compounds that actually carry data. No point resolving a
# dictionary entry nobody ever tested.
tested = sorted(set(good["test_cas"].dropna()))
print(f"organofluorine compounds with uncensored data: {len(tested)}")


def cas_from_ecotox(raw):
    """ECOTOX stores CAS with the hyphens stripped. Put them back.

    The format is always <body>-<2 digits>-<1 check digit>, so we rebuild from
    the right-hand end and whatever remains is the body.
    """
    s = str(raw).strip()
    if not s.isdigit() or len(s) < 5:
        return None
    return f"{s[:-3]}-{s[-3:-1]}-{s[-1]}"


def fetch(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode())
        except Exception as exc:
            if k == tries - 1:
                return {"__error__": str(exc)}
            time.sleep(1.5 * (k + 1))
    return None


rows = []
t0 = time.time()
for i, raw in enumerate(tested, 1):
    cas = cas_from_ecotox(raw)
    rec = {"test_cas": raw, "cas": cas, "smiles": None, "cid": None,
           "mw": None, "formula": None, "err": None}
    if cas is None:
        rec["err"] = "unparseable CAS"
        rows.append(rec)
        continue

    q = urllib.parse.quote(cas)
    # PubChem renamed these properties in 2025: what used to be
    # IsomericSMILES is now plain "SMILES", and CanonicalSMILES became
    # "ConnectivitySMILES". Asking for the old names still returns a 200 with
    # the new keys, which is how the first run silently resolved nothing --- a
    # reminder to check the payload rather than the status code.
    j = fetch(f"{BASE}/compound/name/{q}/property/"
              f"SMILES,ConnectivitySMILES,MolecularWeight,MolecularFormula/JSON")
    if j and "PropertyTable" in j:
        p = j["PropertyTable"]["Properties"][0]
        rec["cid"] = p.get("CID")
        rec["smiles"] = p.get("SMILES") or p.get("ConnectivitySMILES")
        rec["mw"] = p.get("MolecularWeight")
        rec["formula"] = p.get("MolecularFormula")
    else:
        rec["err"] = (j or {}).get("__error__", "no match")
    rows.append(rec)

    time.sleep(0.21)
    if i % 50 == 0:
        hit = sum(1 for r in rows if r["smiles"])
        print(f"  {i}/{len(tested)}  resolved {hit}  ({time.time() - t0:.0f}s)",
              flush=True)

df = pd.DataFrame(rows)
out = REPORTS / "12_ecotox_smiles.csv"
df.to_csv(out, index=False)
print(f"\nresolved {df['smiles'].notna().sum()} / {len(df)}")
print(f"wrote {out}")
