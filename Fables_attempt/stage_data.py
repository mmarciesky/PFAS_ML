"""Build flat OPERA_DIR and FANG_DIR trees with the filenames lib/datasets.py expects."""
import os, shutil, glob

ROOT = r"C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data"
OUT_O = r"C:\Users\nateb\Documents\ML\Fables_attempt\stage\opera"
OUT_F = r"C:\Users\nateb\Documents\ML\Fables_attempt\stage\adme"
for d in (OUT_O, OUT_F):
    os.makedirs(d, exist_ok=True)

print("=== inventory ===")
for dirpath, _, files in os.walk(ROOT):
    for f in files:
        if f.lower().endswith((".sdf", ".csv", ".txt", ".tsv")):
            p = os.path.join(dirpath, f)
            print(f"{os.path.getsize(p)//1024:>8} KB  {os.path.relpath(p, ROOT)}")

WANT = {
    "BP_QR.sdf": "T1_phys_boiling_point",
    "MP_QR.sdf": "T1_phys_melting_point",
    "VP_QR.sdf": "T1_phys_vapour_pressure",
    "WS_QR.sdf": "T1_phys_water_solubility",
    "FU_QR.csv": "T1_bio_fraction_unbound",
}
print("\n=== staging opera ===")
for target, folder in WANT.items():
    src = None
    for p in glob.glob(os.path.join(ROOT, folder, "data", "*")):
        b = os.path.basename(p)
        if b == target or b.endswith("_" + target) or b == "OPERA_" + target:
            src = p
            break
    dst = os.path.join(OUT_O, target)
    if src and not os.path.exists(dst):
        shutil.copy2(src, dst)
    print(("OK   " if src else "MISS "), target, "<-", os.path.basename(src) if src else "?")

print("\n=== staging adme ===")
for p in glob.glob(os.path.join(ROOT, "T1_bio_*", "data", "*")):
    b = os.path.basename(p)
    if b.startswith("ADME_"):
        dst = os.path.join(OUT_F, b)
        if not os.path.exists(dst):
            shutil.copy2(p, dst)
        print("OK  ", b)
print("\nopera:", sorted(os.listdir(OUT_O)))
print("adme :", sorted(os.listdir(OUT_F)))
