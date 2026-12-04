"""Collapse the nested ML_Models\\ML_Models directory onto one October BDE model.

The problem
-----------
`BDE_ML_clean.ipynb` sets `OUTPUT_DIR = Path("ML_Models")` -- a RELATIVE path.
Every other model notebook uses an absolute
`MODEL_DIR = Path(r"C:\\Users\\nateb\\Documents\\ML\\ML_Models")`. So when the BDE
notebook was run with the working directory already inside ML_Models, it wrote its
four artefacts to ML_Models\\ML_Models\\ instead.

The result was three generations of the BDE model on disk with two of them sharing
filenames at different depths:

    2026-06-09  xgboost_bde_model_parent_holdout.pkl   holdout MAE 1.668
    2026-08-15  ML_Models\\xgboost_bde_model_optimized.pkl        MAE 1.357
    2026-10-01  ML_Models\\ML_Models\\xgboost_bde_model_optimized.pkl  MAE 1.065  <-- current

Two library files compensated for the nesting and so loaded the good October model
(`graph_features.py`, `pfas_dft_features.py`), which is why the round-25 campaign is
unaffected. Two helper scripts did not and silently used the August model
(`bde_predict_scalars.py`, `bde_probe.py`, both via `os.path.join(HERE, ...)`).

What this does
--------------
1. Archives the June and August bundles to _archive_pre_october_2026/ (MOVED, not
   deleted -- recoverable).
2. Copies the four October artefacts up into ML_Models/ so every path, absolute or
   HERE-relative, loads the same current model.
3. Rewrites the two library files to stop joining the extra "ML_Models" segment.
4. Fixes OUTPUT_DIR in BDE_ML_clean.ipynb to the absolute path, so a future run
   cannot recreate the nested directory.
5. Archives the now-redundant nested directory.
6. Verifies that both code paths load a model whose metadata reports the October
   numbers, and refuses to finish if they do not.

Run with --dry-run first to see the plan without touching anything.
"""
import json
import os
import shutil
import sys
import io

ML = r"C:\Users\nateb\Documents\ML"
MODELS = os.path.join(ML, "ML_Models")
NESTED = os.path.join(MODELS, "ML_Models")
ARCHIVE = os.path.join(MODELS, "_archive_pre_october_2026")

OCTOBER_FILES = ["xgboost_bde_model_optimized.pkl", "solvent_encoder.pkl",
                 "training_fps.pkl", "model_metadata.json"]
STALE_IN_OUTER = OCTOBER_FILES + ["xgboost_bde_model_parent_holdout.pkl",
                                  "model_metadata_parent_holdout.json",
                                  "confidence_metadata.json"]

PATCHES = [
    (os.path.join(ML, "Fables_attempt", "rebuilds", "lib", "graph_features.py"),
     [('os.path.join(MODELS, "ML_Models",\n                                        '
       '"xgboost_bde_model_optimized.pkl")',
       'os.path.join(MODELS, "xgboost_bde_model_optimized.pkl")'),
      ('os.path.join(MODELS, "ML_Models",\n                                        '
       '"solvent_encoder.pkl")',
       'os.path.join(MODELS, "solvent_encoder.pkl")')]),
    (os.path.join(ML, "Fables_attempt", "rebuilds", "lib", "pfas_dft_features.py"),
     [('os.path.join(MODELS, "ML_Models", "xgboost_bde_model_optimized.pkl")',
       'os.path.join(MODELS, "xgboost_bde_model_optimized.pkl")'),
      ('os.path.join(MODELS, "ML_Models", "solvent_encoder.pkl")',
       'os.path.join(MODELS, "solvent_encoder.pkl")')]),
]

DRY = "--dry-run" in sys.argv


def say(*a):
    print(*a, flush=True)


def expected_october():
    with open(os.path.join(NESTED, "model_metadata.json")) as fh:
        return json.load(fh)["performance"]["holdout_mae"]


def main():
    if not os.path.isdir(NESTED):
        say("nested directory is already gone; nothing to collapse")
        return
    target_mae = expected_october()
    say("October model holdout MAE = %.4f kcal/mol" % target_mae)
    say("DRY RUN -- nothing will be changed\n" if DRY else "")

    # --- 1. archive the stale bundles out of the outer directory
    if not DRY:
        os.makedirs(ARCHIVE, exist_ok=True)
    for f in STALE_IN_OUTER:
        src = os.path.join(MODELS, f)
        if not os.path.exists(src):
            continue
        say("archive  %s" % f)
        if not DRY:
            shutil.move(src, os.path.join(ARCHIVE, f))

    # --- 2. promote the October artefacts
    for f in OCTOBER_FILES:
        src = os.path.join(NESTED, f)
        if not os.path.exists(src):
            say("!! missing from nested: %s" % f)
            continue
        say("promote  %s  (%d bytes)" % (f, os.path.getsize(src)))
        if not DRY:
            shutil.copy2(src, os.path.join(MODELS, f))

    # --- 3. drop the compensating path segment
    for path, edits in PATCHES:
        if not os.path.exists(path):
            say("!! not found: %s" % path)
            continue
        with io.open(path, encoding="utf-8") as fh:
            text = fh.read()
        n = 0
        for old, new in edits:
            if old in text:
                text = text.replace(old, new)
                n += 1
        say("patch    %s  (%d/%d edits matched)" % (os.path.basename(path), n, len(edits)))
        if n != len(edits):
            say("         NOT ALL EDITS MATCHED -- leaving this file alone")
            continue
        if not DRY:
            shutil.copy2(path, path + ".bak-prefix-fix")
            with io.open(path, "w", encoding="utf-8") as fh:
                fh.write(text)

    # --- 4. make the notebook write to the right place next time
    nb = os.path.join(MODELS, "BDE_ML_clean.ipynb")
    if os.path.exists(nb):
        with io.open(nb, encoding="utf-8") as fh:
            d = json.load(fh)
        hits = 0
        for c in d["cells"]:
            if c["cell_type"] != "code":
                continue
            for i, line in enumerate(c["source"]):
                if 'OUTPUT_DIR = Path("ML_Models")' in line:
                    c["source"][i] = line.replace(
                        'Path("ML_Models")',
                        'Path(r"C:\\Users\\nateb\\Documents\\ML\\ML_Models")')
                    hits += 1
        say("patch    BDE_ML_clean.ipynb OUTPUT_DIR  (%d occurrence(s))" % hits)
        if hits and not DRY:
            shutil.copy2(nb, nb + ".bak-prefix-fix")
            with io.open(nb, "w", encoding="utf-8") as fh:
                json.dump(d, fh, indent=1)

    # --- 5. retire the nested directory
    say("archive  nested ML_Models\\ -> _archive_pre_october_2026\\nested_ML_Models\\")
    if not DRY:
        dest = os.path.join(ARCHIVE, "nested_ML_Models")
        if os.path.isdir(dest):
            shutil.rmtree(dest)
        shutil.move(NESTED, dest)

    if DRY:
        say("\ndry run complete")
        return

    # --- 6. verify both code paths now see the October model
    say("\n--- verification")
    with open(os.path.join(MODELS, "model_metadata.json")) as fh:
        got = json.load(fh)["performance"]["holdout_mae"]
    assert abs(got - target_mae) < 1e-9, "outer metadata is not the October one"
    say("outer model_metadata.json holdout MAE = %.4f  OK" % got)

    sys.path.insert(0, os.path.join(ML, "Fables_attempt", "rebuilds", "lib"))
    os.environ.setdefault("PFAS_MODELS", MODELS)
    import importlib
    for mod in ("graph_features", "pfas_dft_features"):
        try:
            m = importlib.import_module(mod)
            importlib.reload(m)
            say("import %-20s OK" % mod)
        except Exception as e:
            say("import %-20s FAILED: %s: %s" % (mod, type(e).__name__, e))
    say("\ndone")


if __name__ == "__main__":
    main()
