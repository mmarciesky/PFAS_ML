"""Fix two portability/naming bugs found after the first BP run.

1. gnn_run.DFT_COLS used display names that do not exist in the feature frame.
   Real columns are: logKow, logKaw, dipole, gap_neutral, gap_anionic,
   oxidation, reduction. Only 4 of 7 matched, so both DFT arms silently ran on
   a partial feature block - missing dipole, oxidation and reduction, the three
   round 24 found most useful on the PFAS cell.

2. featcache.CACHE defaulted to a Linux absolute path, which on Windows
   resolves to C:\\home\\claude\\rebuilds\\cache - outside the project.
"""
# ---- 1. DFT_COLS -----------------------------------------------------------
P = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\gnn_run.py"
s = open(P, encoding="utf-8").read()
old = '''DFT_COLS = ["logKow", "logKaw", "dipole_moment", "gap_neutral",
            "gap_anionic", "oxidation_potential", "reduction_potential"]'''
new = '''# These must match the column names all_features() actually emits. An earlier
# run used display names (dipole_moment, oxidation_potential,
# reduction_potential) that do not exist, so only 4 of 7 features reached the
# model. Verified against the cached parquet before fixing.
DFT_COLS = ["logKow", "logKaw", "dipole", "gap_neutral",
            "gap_anionic", "oxidation", "reduction"]'''
assert s.count(old) == 1, f"DFT_COLS marker count={s.count(old)}"
s = s.replace(old, new)

# fail loudly rather than silently under-featuring
old2 = '''    else:
        cols = [c for c in DFT_COLS if c in F.columns]
    if not cols:
        return None, []'''
new2 = '''    else:
        cols = [c for c in DFT_COLS if c in F.columns]
        missing = [c for c in DFT_COLS if c not in F.columns]
        if missing:
            raise KeyError(
                f"DFT feature columns absent from the feature frame: {missing}. "
                f"Present: {sorted(F.columns)[:40]}")
    if not cols:
        return None, []'''
assert s.count(old2) == 1, f"guard marker count={s.count(old2)}"
s = s.replace(old2, new2)
open(P, "w", encoding="utf-8").write(s)
print("gnn_run.py: DFT_COLS corrected to 7 real names + loud guard added")

# ---- 2. featcache path -----------------------------------------------------
P2 = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\featcache.py"
t = open(P2, encoding="utf-8").read()
oldc = 'CACHE = os.environ.get("PFAS_FEAT_CACHE", "/home/claude/rebuilds/cache")'
newc = ('CACHE = os.environ.get("PFAS_FEAT_CACHE") or os.path.join(\n'
        '    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")')
assert t.count(oldc) == 1
t = t.replace(oldc, newc)
open(P2, "w", encoding="utf-8").write(t)
print("featcache.py: cache now lives next to lib/, not C:\\home\\claude")
