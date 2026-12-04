"""
01_verify_assets.py  --  Does every model load, and does it expect the
features our pipeline actually builds?

Nothing here trains or changes anything. It opens each saved model, asks it
how many features it wants, builds that many with the project's own helper
code, and checks the two numbers agree. A model whose width is wrong will
still predict -- it will just predict nonsense -- so this is the check that
has to pass before any result means anything.

Writes reports/01_assets.txt and reports/01_assets.json.
"""

import json, os, pickle, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ML   = Path(r"C:\Users\nateb\Documents\ML")
HERE = ML / "Fables_attempt"
REP  = HERE / "reports"
REP.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ML / "src"))
sys.path.insert(0, str(ML / "App"))

import numpy as np, pandas as pd, sklearn, xgboost, rdkit
import property_utils as PU
import partition_utils as QU

LINES = []
def say(s=""):
    print(s)
    LINES.append(str(s))

say("ENVIRONMENT")
say(f"  python {sys.version.split()[0]}   sklearn {sklearn.__version__}   "
    f"xgboost {xgboost.__version__}   rdkit {rdkit.__version__}   pandas {pd.__version__}")
say()

report = {"env": {"python": sys.version.split()[0], "sklearn": sklearn.__version__,
                  "xgboost": xgboost.__version__, "rdkit": rdkit.__version__},
          "bde_candidates": {}, "property_models": {}, "data": {}}

# ---------------------------------------------------------------- BDE model
# Two folders hold a file by this name. They are not the same model, so we
# look at both and let the metadata say which is current.
say("BDE MODEL CANDIDATES")
for label, d in [("ML_Models", ML / "ML_Models"),
                 ("ML_Models/ML_Models", ML / "ML_Models" / "ML_Models")]:
    try:
        with open(d / "xgboost_bde_model_optimized.pkl", "rb") as f:
            m = pickle.load(f)
        with open(d / "model_metadata.json") as f:
            md = json.load(f)
        ti = md.get("training_info", {})
        perf = md.get("performance", {})
        info = {
            "dir": str(d),
            "n_features_in": int(getattr(m, "n_features_in_", -1)),
            "n_features_metadata": ti.get("n_features"),
            "n_dev_parents": ti.get("n_dev_parents"),
            "n_dev_samples": ti.get("n_dev_samples"),
            "cv_strategy": ti.get("cv_strategy"),
            "date_trained": md.get("date_trained"),
            "cv_mae": perf.get("cv_mae"),
            "holdout_mae": perf.get("holdout_mae"),
            "holdout_r2": perf.get("holdout_r2"),
            "baseline_cv_mae": perf.get("baseline_cv_mae"),
        }
        report["bde_candidates"][label] = info
        say(f"  [{label}]")
        for k in ["date_trained", "n_features_in", "n_features_metadata", "n_dev_parents",
                  "n_dev_samples", "cv_strategy", "cv_mae", "holdout_mae", "holdout_r2",
                  "baseline_cv_mae"]:
            say(f"      {k:22s} {info[k]}")
    except Exception as e:
        say(f"  [{label}] FAILED: {type(e).__name__}: {e}")
        report["bde_candidates"][label] = {"error": f"{type(e).__name__}: {e}"}
say()

# ----------------------------------------------------- whole-molecule models
MODELS = ML / "ML_Models"
PROPERTY = ["dipole_moment", "homo_lumo_gap", "oxidation_potential", "reduction_potential"]
PARTITION = ["logKow", "logKaw"]
PROBE = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"   # PFOA, neutral

say("WHOLE-MOLECULE MODELS  (width check on PFOA)")
for prefix in PROPERTY:
    row = {"loader": "property_utils"}
    try:
        model, enc, fps, md = PU.load_property_model(prefix, model_dir=MODELS)
        ti = md.get("training_info", {})
        conf = md.get("confidence", {})
        row.update({
            "target": md.get("target"), "date_trained": md.get("date_trained"),
            "feature_order": PU.get_feature_order(md),
            "n_features_in": int(getattr(model, "n_features_in_", -1)),
            "n_dev_samples": ti.get("n_dev_samples"), "n_unique_groups": ti.get("n_unique_groups"),
            "n_training_fps": len(fps) if fps is not None else None,
            "encoder_keys": sorted(list(enc.keys())) if isinstance(enc, dict) else str(type(enc)),
            "conformal_by_class": bool(conf.get("conformal_by_class")),
            "domain_threshold": conf.get("domain_threshold"),
        })
        need_solvent = "solvent" in row["feature_order"]
        out = PU.predict_with_confidence(PROBE, model, enc, fps, md,
                                         solvent="Water" if need_solvent else None)
        built = len(PU.build_feature_blocks(PROBE, enc, md,
                    solvent="Water" if need_solvent else None)[0])
        row.update({"features_built": built,
                    "width_ok": built == row["n_features_in"],
                    "probe_prediction": round(out["prediction"], 4),
                    "probe_conformal_90": round(out["conformal_90"], 4),
                    "probe_conformal_source": out["conformal_90_source"],
                    "probe_charge_class": out["charge_class"],
                    "probe_charge_in_training": out["charge_class_in_training"],
                    "probe_in_domain": out["in_domain"]})
        say(f"  {prefix}")
        for k in ["target", "date_trained", "feature_order", "n_features_in", "features_built",
                  "width_ok", "n_dev_samples", "n_unique_groups", "n_training_fps",
                  "encoder_keys", "conformal_by_class", "probe_prediction",
                  "probe_conformal_90", "probe_conformal_source", "probe_charge_class",
                  "probe_charge_in_training", "probe_in_domain"]:
            say(f"      {k:26s} {row[k]}")
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        say(f"  {prefix}  FAILED: {row['error']}")
    report["property_models"][prefix] = row
    say()

for prefix in PARTITION:
    row = {"loader": "partition_utils"}
    try:
        model, enc, fps, md = QU.load_partition_model(prefix, model_dir=MODELS)
        ti = md.get("training_info", {})
        conf = md.get("confidence", {})
        out = QU.predict_with_confidence(PROBE, model, enc, fps, md)
        built = QU.build_feature_vector(PROBE).shape[1]
        row.update({
            "target": md.get("target"), "date_trained": md.get("date_trained"),
            "model_kind": ti.get("model"),
            "n_features_in": int(getattr(model, "n_features_in_", -1)),
            "features_built": built,
            "width_ok": built == int(getattr(model, "n_features_in_", -1)),
            "n_dev_samples": ti.get("n_dev_samples"),
            "n_training_fps": len(fps) if fps is not None else None,
            "n_outliers_dropped": ti.get("n_outliers_dropped"),
            "domain_threshold": conf.get("domain_threshold"),
            "probe_prediction": round(out["prediction"], 4),
            "probe_conformal_90": round(out["conformal_90"], 4),
            "probe_headgroup": out["headgroup"], "probe_in_domain": out["in_domain"],
        })
        say(f"  {prefix}")
        for k in ["target", "date_trained", "model_kind", "n_features_in", "features_built",
                  "width_ok", "n_dev_samples", "n_training_fps", "n_outliers_dropped",
                  "domain_threshold", "probe_prediction", "probe_conformal_90",
                  "probe_headgroup", "probe_in_domain"]:
            say(f"      {k:26s} {row[k]}")
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        say(f"  {prefix}  FAILED: {row['error']}")
    report["property_models"][prefix] = row
    say()

# ------------------------------------------------------------------ data
say("DATA TABLES")
for label, p in [("Data/main_table.csv", ML / "Data" / "main_table.csv"),
                 ("Data/BDE_Table.csv", ML / "Data" / "BDE_Table.csv"),
                 ("App/main_table.csv", ML / "App" / "main_table.csv"),
                 ("App/BDE_Table.csv", ML / "App" / "BDE_Table.csv")]:
    try:
        df = pd.read_csv(p, low_memory=False)
        info = {"rows": int(len(df)), "cols": int(df.shape[1]),
                "columns": list(df.columns)[:40]}
        report["data"][label] = info
        say(f"  {label:24s} rows={info['rows']:>7}  cols={info['cols']}")
    except Exception as e:
        say(f"  {label:24s} FAILED: {type(e).__name__}: {e}")
        report["data"][label] = {"error": str(e)}
say()

(REP / "01_assets.txt").write_text("\n".join(LINES), encoding="utf-8")
(REP / "01_assets.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
say(f"wrote {REP / '01_assets.txt'}")
say(f"wrote {REP / '01_assets.json'}")
