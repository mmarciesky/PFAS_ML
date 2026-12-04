"""Smoke test: every artefact the app loads must exist and unpickle."""
import sys, json, pickle, pathlib
sys.path.insert(0, 'src'); sys.path.insert(0, 'App')
ROOT = pathlib.Path('.')
MD = ROOT / 'ML_Models'
ok = True

PREFIXES = ['dipole_moment', 'homo_lumo_gap', 'oxidation_potential',
            'reduction_potential', 'logKow', 'logKaw']
SUFFIXES = ['_model.pkl', '_encoders.pkl', '_training_fps.pkl', '_metadata.json']

print("=== four-file property models ===")
for p in PREFIXES:
    row = []
    for s in SUFFIXES:
        f = MD / f"{p}{s}"
        if not f.exists():
            row.append(f"MISSING{s}"); ok = False; continue
        try:
            if s.endswith('.json'): json.load(open(f))
            else: pickle.load(open(f, 'rb'))
            row.append("ok")
        except Exception as e:
            row.append(f"FAIL {type(e).__name__}"); ok = False
    print(f"  {p:22s} " + "  ".join(f"{a:<22}" for a in row))

print("\n=== BDE model (older naming) ===")
for f in ['xgboost_bde_model_optimized.pkl', 'solvent_encoder.pkl',
          'training_fps.pkl', 'model_metadata.json']:
    path = MD / f
    if not path.exists():
        print(f"  {f:38s} MISSING"); ok = False; continue
    try:
        json.load(open(path)) if f.endswith('.json') else pickle.load(open(path, 'rb'))
        print(f"  {f:38s} ok")
    except Exception as e:
        print(f"  {f:38s} FAIL {type(e).__name__}: {e}"); ok = False

print("\n=== app data tables ===")
for f in ['App/main_table.csv', 'App/BDE_Table.csv', 'Data/main_table.csv', 'Data/BDE_Table.csv']:
    p = ROOT / f
    print(f"  {f:28s} {'ok  %.1f MB' % (p.stat().st_size/1e6) if p.exists() else 'MISSING'}")
    if not p.exists(): ok = False

print("\n=== app imports ===")
for m in ['bde_utils', 'property_utils']:
    try:
        __import__(m); print(f"  src/{m:20s} ok")
    except Exception as e:
        print(f"  src/{m:20s} FAIL {type(e).__name__}: {e}"); ok = False
for m in ['solvent_model_utils', 'partition_utils', 'mol_tools']:
    try:
        __import__(m); print(f"  App/{m:20s} ok")
    except Exception as e:
        print(f"  App/{m:20s} FAIL {type(e).__name__}: {e}"); ok = False

print("\n" + ("ALL GREEN" if ok else "*** FAILURES ABOVE ***"))
sys.exit(0 if ok else 1)
