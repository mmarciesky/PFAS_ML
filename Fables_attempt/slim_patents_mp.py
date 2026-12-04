"""Stream the 638 MB PATENTS melting-point SDF and write a slim CSV.
No rdkit needed here - pure text. The slim CSV goes back to the container for the Rule-16 count.
Usage: python slim_patents_mp.py
"""
import csv, os, sys, collections

BASE = r"C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data\T1_phys_melting_point\data"
TERM = "$" * 4


def iter_records(path, limit=None):
    """Yield {tag: value} per SDF record. Handles EMPTY property values correctly."""
    cur, key, vals, n = {}, None, [], 0
    inprops = False
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n").rstrip("\r")
            if line.startswith(TERM):
                if key is not None:
                    cur[key] = "\n".join(vals).strip()
                yield cur
                n += 1
                if limit and n >= limit:
                    return
                cur, key, vals, inprops = {}, None, [], False
                continue
            if line.startswith("> <") or (line.startswith(">") and "<" in line):
                if key is not None:
                    cur[key] = "\n".join(vals).strip()
                key = line[line.index("<") + 1:line.rindex(">")]
                vals = []
                inprops = True
                continue
            if inprops and key is not None:
                if line == "" and vals:
                    continue
                vals.append(line)


def main():
    path = os.path.join(BASE, "PATENTS_melting_point.sdf")
    if not os.path.exists(path):
        sys.exit("NOT FOUND: " + path)

    # Pass 1: what tags exist, on the first 200 records only.
    tags = collections.Counter()
    for r in iter_records(path, limit=200):
        tags.update(r.keys())
    print("TAGS SEEN IN FIRST 200 RECORDS:")
    for t, c in tags.most_common():
        print("   %-34s %d" % (t, c))

    # Pick the SMILES-bearing and value-bearing tags without guessing names.
    smi_tag = next((t for t in tags if "smiles" in t.lower()), None)
    val_tag = next((t for t in tags if "melting" in t.lower() or t.lower() in ("mp", "value", "tm")), None)
    print("\nCHOSEN  smiles tag = %r   value tag = %r" % (smi_tag, val_tag))

    # Pass 2: stream everything into the slim CSV.
    out = os.path.join(BASE, "PATENTS_mp_slim.csv")
    n = nf = nosmi = 0
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "smiles", "value", "has_F"])
        for r in iter_records(path):
            n += 1
            smi = (r.get(smi_tag) or "").strip() if smi_tag else ""
            val = (r.get(val_tag) or "").strip() if val_tag else ""
            if not smi:
                nosmi += 1
                continue
            # cheap pre-filter: only rows with an F atom need the rdkit pass later
            hasF = 1 if ("F" in smi and not smi.replace("Fe", "").count("F") == 0) else 0
            if hasF:
                nf += 1
            w.writerow([n, smi, val, hasF])
            if n % 50000 == 0:
                print("   ...%d records, %d with an F character" % (n, nf))

    print("\nDONE")
    print("  records          %d" % n)
    print("  no SMILES        %d" % nosmi)
    print("  F character      %d  (upper bound - rdkit decides)" % nf)
    print("  slim csv         %s  (%d bytes)" % (out, os.path.getsize(out)))

    # Also write an F-only file, small enough to stage back to the container.
    fonly = os.path.join(BASE, "PATENTS_mp_Fonly.csv")
    kept = 0
    with open(out, newline="", encoding="utf-8") as src, open(fonly, "w", newline="", encoding="utf-8") as dst:
        rd = csv.DictReader(src)
        w = csv.writer(dst)
        w.writerow(["idx", "smiles", "value"])
        for row in rd:
            if row["has_F"] == "1":
                w.writerow([row["idx"], row["smiles"], row["value"]])
                kept += 1
    print("  F-only csv       %s  (%d rows, %d bytes)" % (fonly, kept, os.path.getsize(fonly)))


if __name__ == "__main__":
    main()
