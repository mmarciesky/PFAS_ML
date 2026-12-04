import os, glob
import pandas as pd
for d in [r"C:\home\claude\rebuilds\cache",
          r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\cache"]:
    fs = sorted(glob.glob(os.path.join(d, "*.parquet")))
    print(f"{d}  -> {len(fs)} parquet")
    if not fs:
        continue
    F = pd.read_parquet(fs[0])
    print("  inspecting:", os.path.basename(fs[0]), " shape", F.shape)
    want = ["logKow", "logKaw", "dipole_moment", "gap_neutral", "gap_anionic",
            "oxidation_potential", "reduction_potential"]
    for w in want:
        print(f"    {w:22s}", "FOUND" if w in F.columns else "MISSING")
    print("  non-BDE columns actually present:")
    for c in F.columns:
        if not (c.startswith("bde") or c.startswith("CF") or c.startswith("CH")
                or c.startswith("CC") or c.startswith("n_") or c.startswith("frac")):
            print("     ", c)
    break
