"""Sweep the ThermoML archive for fluorine coverage and property vocabulary.

NIST publishes no counts for this archive, so the fluorinated content is
genuinely unknown until it is opened. It is the only route in this project to a
thousands-of-compounds thermophysical set with a citation attached to every
single data point -- which is the column every other source in the fluids
branch lacks. Of roughly 120 curated compilations reached via PyPI, exactly one
carried a reference column.

Parsing notes:
  - ThermoML v4 is namespaced and the namespace URI varies between deposits, so
    every tag is matched on its local name only.
  - Compounds are deduplicated on StandardInChIKey across files, because the
    same substance appears in hundreds of articles and a raw count of
    <Compound> elements would overstate by orders of magnitude.
  - Fluorine is detected from sFormulaMolec by element-symbol tokenising, never
    by substring, so Fe, Fr, Fl and Fm cannot false-positive.
  - Property names are attributed to the compounds of their own
    PureOrMixtureData block, so "which compounds have a vapour pressure" is
    answered from the archive's own vocabulary rather than guessed.
"""
import csv
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else None

ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")


def has_fluorine(formula):
    if not formula:
        return False
    # strip charges and whitespace, then tokenise element symbols
    s = re.sub(r"[^A-Za-z0-9]", "", formula)
    for sym, _ in ELEMENT.findall(s):
        if sym == "F":
            return True
    return False


def local(tag):
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def text_of(node, name):
    for child in node.iter():
        if local(child.tag) == name and child.text:
            return child.text.strip()
    return None


compounds = {}           # inchikey -> dict
props_by_key = defaultdict(set)
dois_by_key = defaultdict(set)
prop_blocks = Counter()
prop_fluor = defaultdict(set)
journals = Counter()
years = Counter()
articles = set()
files_parsed = 0
files_failed = 0

for dirpath, _, filenames in os.walk(ROOT):
    for fn in filenames:
        if not fn.lower().endswith(".xml"):
            continue
        path = os.path.join(dirpath, fn)
        try:
            tree = ET.parse(path)
        except Exception:
            files_failed += 1
            continue
        files_parsed += 1
        root = tree.getroot()

        doi = pub = yr = None
        for node in root.iter():
            if local(node.tag) == "Citation":
                doi = text_of(node, "sDOI")
                pub = text_of(node, "sPubName")
                yr = text_of(node, "yrPubYr")
                break
        if doi:
            articles.add(doi)
        else:
            articles.add("file:" + fn)
        if pub:
            journals[pub] += 1
        if yr:
            years[yr] += 1

        # regnum -> inchikey for this file
        reg2key = {}
        for node in root.iter():
            if local(node.tag) != "Compound":
                continue
            key = text_of(node, "sStandardInChIKey")
            formula = text_of(node, "sFormulaMolec")
            name = text_of(node, "sCommonName")
            inchi = text_of(node, "sStandardInChI")
            reg = None
            for sub in node.iter():
                if local(sub.tag) == "RegNum":
                    reg = text_of(sub, "nOrgNum")
                    break
            if not key:
                key = inchi or name or formula
            if not key:
                continue
            if reg:
                reg2key[reg] = key
            if key not in compounds:
                compounds[key] = {
                    "inchikey": key,
                    "name": name or "",
                    "formula": formula or "",
                    "fluorine": has_fluorine(formula),
                }
            elif not compounds[key]["formula"] and formula:
                compounds[key]["formula"] = formula
                compounds[key]["fluorine"] = has_fluorine(formula)
            if doi:
                dois_by_key[key].add(doi)

        # attribute property names to the compounds of each data block
        for node in root.iter():
            if local(node.tag) != "PureOrMixtureData":
                continue
            keys = set()
            for sub in node.iter():
                if local(sub.tag) == "Component":
                    reg = None
                    for r in sub.iter():
                        if local(r.tag) == "RegNum":
                            reg = text_of(r, "nOrgNum")
                            break
                    if reg and reg in reg2key:
                        keys.add(reg2key[reg])
            names = set()
            for sub in node.iter():
                if local(sub.tag) == "Property":
                    pn = text_of(sub, "ePropName")
                    if pn:
                        names.add(pn)
            for pn in names:
                prop_blocks[pn] += 1
                for k in keys:
                    props_by_key[k].add(pn)
                    if compounds.get(k, {}).get("fluorine"):
                        prop_fluor[pn].add(k)

fl = [c for c in compounds.values() if c["fluorine"]]

print("=" * 72)
print("ThermoML sweep")
print("=" * 72)
print(f"  xml files parsed            {files_parsed:>8,}")
print(f"  xml files unparseable       {files_failed:>8,}")
print(f"  distinct articles           {len(articles):>8,}")
print(f"  distinct compounds          {len(compounds):>8,}")
print(f"  FLUORINE-CONTAINING         {len(fl):>8,}   ({100*len(fl)/max(len(compounds),1):.1f}%)")

print(f"\n  journals:")
for j, n in journals.most_common(10):
    print(f"      {j[:52]:54s} {n:>6,}")

if years:
    ys = sorted(y for y in years if y.isdigit())
    if ys:
        print(f"\n  publication years           {ys[0]} to {ys[-1]}")

print(f"\n  properties, by block count (fluorinated compounds carrying it):")
for pn, n in prop_blocks.most_common(45):
    print(f"      {pn[:50]:52s} {n:>7,} blocks   {len(prop_fluor.get(pn, ())):>5,} F")

print(f"\n  fluorinated compounds with the most properties:")
ranked = sorted(fl, key=lambda c: -len(props_by_key.get(c["inchikey"], ())))
for c in ranked[:15]:
    np_ = len(props_by_key.get(c["inchikey"], ()))
    nd = len(dois_by_key.get(c["inchikey"], ()))
    print(f"      {c['name'][:36]:38s} {c['formula'][:14]:16s} {np_:>3} props  {nd:>4} articles")

if OUT:
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["inchikey", "name", "formula", "fluorine",
                    "n_properties", "properties", "n_articles", "dois"])
        for c in compounds.values():
            k = c["inchikey"]
            p = sorted(props_by_key.get(k, ()))
            d = sorted(dois_by_key.get(k, ()))
            w.writerow([k, c["name"], c["formula"], int(c["fluorine"]),
                        len(p), "|".join(p), len(d), "|".join(d)])
    print(f"\nwrote {OUT}")
