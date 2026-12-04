"""
01_verify_charge_bug.py
TASK 1 -- verify whether the 'lowercase charge_class -> all-zero one-hot' bug is
still live at prediction time.

For every deployed model:
  * report feature_order, encoder keys, and the FITTED categories of the
    charge_class / solvent encoders (the casing the model was trained on)
  * derive the charge class the way the app derives it, and report the casing
  * build the one-hot block the way the LIVE app code builds it, and the way the
    OLD (buggy) code built it -- raw lowercase straight into transform()
  * predict a probe set both ways and report the per-model difference

Live app modules under test:
  src/property_utils.py        -- redox + any 4-file model (no solvent block)
  App/solvent_model_utils.py   -- dipole / homo_lumo (solvent + charge blocks)

Nothing is trained, nothing is written except the report.
Output: improve/_out/01_charge_bug_verdict.txt  (+ .csv of the per-molecule deltas)
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

ML = r"C:\Users\nateb\Documents\ML"
MODEL_DIR = os.path.join(ML, "ML_Models")
OUT_DIR = os.path.join(MODEL_DIR, "improve", "_out")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(ML, "src"))
sys.path.insert(0, os.path.join(ML, "App"))

import property_utils as pu          # noqa: E402
import solvent_model_utils as smu    # noqa: E402

REPORT = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    REPORT.append(line)


# Probe molecules: a spread of neutrals and anions from the PFAS space, plus one
# cation (a genuinely untrained class -- must stay a zero block and be flagged).
PROBES = [
    ("trifluoroacetate",        "[O-]C(=O)C(F)(F)F"),
    ("PFOA anion",              "[O-]C(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
    ("PFBS anion",              "[O-]S(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
    ("acetate",                 "CC(=O)[O-]"),
    ("methanesulfonate",        "CS(=O)(=O)[O-]"),
    ("trifluoroacetic acid",    "OC(=O)C(F)(F)F"),
    ("TFE",                     "OCC(F)(F)F"),
    ("hexafluoropropene",       "FC(F)=C(F)C(F)(F)F"),
    ("nitrobenzene",            "O=[N+]([O-])c1ccccc1"),
    ("1,4-dinitrobenzene",      "O=[N+]([O-])c1ccc([N+](=O)[O-])cc1"),
    ("tetramethylammonium",     "C[N+](C)(C)C"),
]

PREFIXES = ["reduction_potential", "oxidation_potential", "dipole_moment",
            "homo_lumo_gap", "logKow", "logKaw"]

say("=" * 100)
say("PART A -- what casing was each encoder FITTED on, and what does the app derive?")
say("=" * 100)

enc_info = {}
for prefix in PREFIXES:
    epath = os.path.join(MODEL_DIR, f"{prefix}_encoders.pkl")
    mpath = os.path.join(MODEL_DIR, f"{prefix}_metadata.json")
    if not os.path.exists(epath):
        say(f"\n{prefix}: no {prefix}_encoders.pkl -- skipped")
        continue
    with open(epath, "rb") as f:
        enc = pickle.load(f)
    meta = json.load(open(mpath)) if os.path.exists(mpath) else {}
    order = (meta.get("training_info", {}) or {}).get("feature_order")
    say(f"\n{prefix}")
    say(f"  feature_order : {order}")
    say(f"  encoder keys  : {sorted(enc.keys()) if isinstance(enc, dict) else type(enc)}")
    chg = enc.get("charge_class") or enc.get("protonation") if isinstance(enc, dict) else None
    if chg is not None:
        cats = list(chg.categories_[0])
        say(f"  charge_class categories (as FITTED): {cats}")
        say(f"  handle_unknown                     : {getattr(chg, 'handle_unknown', '?')}")
        enc_info[prefix] = cats
    else:
        say("  charge_class categories            : (no charge encoder -- this model has no charge block)")
    if isinstance(enc, dict) and "solvent" in enc:
        say(f"  solvent categories (as FITTED)     : {list(enc['solvent'].categories_[0])}")
    say(f"  n_descriptor_cols                   : {len(enc.get('descriptor_cols') or []) if isinstance(enc, dict) else 0}")

say("")
say("app-derived charge class, per probe molecule (this is the value fed to the encoder):")
for name, smi in PROBES:
    say(f"  {name:<24s} property_utils.get_protonation_state -> {pu.get_protonation_state(smi)!r:<12s} "
        f"solvent_model_utils.protonation_from_smiles -> {smu.protonation_from_smiles(smi)!r}")

say("")
say("=" * 100)
say("PART B -- is the one-hot block actually non-zero on the LIVE code path?")
say("=" * 100)


def onehot_live_property_utils(smi, enc):
    """Exactly what src/property_utils.build_feature_blocks does for the charge block."""
    chg = pu._charge_encoder(enc)
    proto = pu.get_protonation_state(smi)
    value = pu.match_category(proto, chg)
    return chg.transform([[value]]).flatten(), proto, value


def onehot_buggy(smi, enc):
    """The pre-fix behaviour: raw lowercase straight into transform()."""
    chg = pu._charge_encoder(enc)
    proto = pu.get_protonation_state(smi)
    return chg.transform([[proto]]).flatten(), proto, proto


rows = []
for prefix, cats in enc_info.items():
    with open(os.path.join(MODEL_DIR, f"{prefix}_encoders.pkl"), "rb") as f:
        enc = pickle.load(f)
    say(f"\n{prefix}   (categories {cats})")
    for name, smi in PROBES:
        live, proto, value = onehot_live_property_utils(smi, enc)
        buggy, _, _ = onehot_buggy(smi, enc)
        rows.append(dict(model=prefix, molecule=name, derived=proto, matched=value,
                         live_block=list(map(int, live)), old_block=list(map(int, buggy)),
                         live_all_zero=bool(live.sum() == 0),
                         old_all_zero=bool(buggy.sum() == 0)))
        say(f"  {name:<24s} derived {proto:<9s} -> matched {str(value):<9s} "
            f"live {list(map(int, live))}  old/buggy {list(map(int, buggy))}"
            f"{'   <-- LIVE BLOCK IS ALL ZERO' if live.sum() == 0 else ''}")

blocks_df = pd.DataFrame(rows)
blocks_df.to_csv(os.path.join(OUT_DIR, "01_onehot_blocks.csv"), index=False)

say("")
say("=" * 100)
say("PART C -- prediction difference, live path vs the old buggy path")
say("=" * 100)

delta_rows = []

# --- models with no solvent block: src/property_utils.py
for prefix in ["reduction_potential", "oxidation_potential"]:
    if prefix not in enc_info:
        continue
    model, enc, fps, meta = pu.load_property_model(prefix, MODEL_DIR)
    say(f"\n{prefix}  (src/property_utils.py path, feature_order "
        f"{pu.get_feature_order(meta)})")
    say(f"  {'molecule':<24s} {'live pred':>10s} {'old pred':>10s} {'delta':>9s}  charge_class_in_training")
    for name, smi in PROBES:
        canon = pu.canonicalize_smiles(smi)
        row_live, flags, info = pu.build_feature_blocks(canon, enc, meta)
        # old path: identical except the charge block uses the raw lowercase value
        chg = pu._charge_encoder(enc)
        proto = pu.get_protonation_state(canon)
        order = pu.get_feature_order(meta)
        blocks = []
        for blk in order:
            if blk == "fingerprint":
                blocks.append(np.asarray(pu.smiles_to_fp(canon), dtype=float))
            elif blk in ("charge_class", "protonation"):
                blocks.append(chg.transform([[proto]]).flatten().astype(float))
            elif blk == "descriptors":
                blocks.append(pu.build_descriptor_block(
                    canon, enc["descriptor_cols"], enc.get("descriptor_medians")))
            elif blk == "scalars":
                blocks.append(pu.build_descriptor_block(
                    canon, enc.get("scalar_cols") or [], enc.get("descriptor_medians")))
            else:
                raise ValueError(blk)
        row_old = np.hstack(blocks)
        p_live = float(model.predict(row_live.reshape(1, -1))[0])
        p_old = float(model.predict(row_old.reshape(1, -1))[0])
        delta_rows.append(dict(model=prefix, solvent=None, molecule=name,
                               derived=proto, matched=info["charge_class"],
                               pred_live=p_live, pred_old_buggy=p_old,
                               delta=p_live - p_old,
                               charge_in_training=info["charge_class_in_training"]))
        say(f"  {name:<24s} {p_live:>10.4f} {p_old:>10.4f} {p_live - p_old:>+9.4f}  "
            f"{info['charge_class_in_training']}")

# --- models with a solvent block: App/solvent_model_utils.py
for prefix in ["dipole_moment", "homo_lumo_gap"]:
    if prefix not in enc_info:
        continue
    model, enc, fps, meta = smu.load_solvent_model(prefix, MODEL_DIR)
    solvent = smu.solvent_options(enc)[0]
    order = smu.get_feature_order(meta, enc)
    say(f"\n{prefix}  (App/solvent_model_utils.py path, solvent={solvent!r}, feature_order {order})")
    say(f"  {'molecule':<24s} {'live pred':>10s} {'old pred':>10s} {'delta':>9s}  charge_class_in_training")
    chg = smu.charge_encoder(enc)
    for name, smi in PROBES:
        X_live, proto = smu.build_feature_vector(smi, solvent, enc, None, meta)
        blocks = []
        for blk in order:
            if blk == "fingerprint":
                blocks.append(np.asarray(smu.smiles_to_fp_array(smi), dtype=float))
            elif blk == "solvent":
                blocks.append(enc["solvent"].transform([[solvent]]).flatten().astype(float))
            elif blk in ("charge_class", "protonation"):
                blocks.append(chg.transform([[proto]]).flatten().astype(float))   # raw lowercase
            elif blk == "descriptors":
                blocks.append(smu.build_descriptor_block(
                    smi, enc["descriptor_cols"], enc.get("descriptor_medians")))
            elif blk == "scalars":
                cols = list(enc.get("scalar_cols") or smu.SCALAR_ORDER)
                s = smu.compute_scalars(smi)
                blocks.append(np.array([s[c] for c in cols], dtype=float)
                              if all(c in s for c in cols)
                              else smu.build_descriptor_block(smi, cols, enc.get("descriptor_medians")))
            else:
                raise ValueError(blk)
        X_old = np.hstack(blocks).reshape(1, -1)
        p_live = float(model.predict(X_live)[0])
        p_old = float(model.predict(X_old)[0])
        known = smu.category_known(proto, chg)
        delta_rows.append(dict(model=prefix, solvent=solvent, molecule=name,
                               derived=proto, matched=smu.match_category(proto, chg),
                               pred_live=p_live, pred_old_buggy=p_old,
                               delta=p_live - p_old, charge_in_training=known))
        say(f"  {name:<24s} {p_live:>10.4f} {p_old:>10.4f} {p_live - p_old:>+9.4f}  {known}")

delta_df = pd.DataFrame(delta_rows)
delta_df.to_csv(os.path.join(OUT_DIR, "01_prediction_deltas.csv"), index=False)

say("")
say("=" * 100)
say("SUMMARY")
say("=" * 100)
if len(delta_df):
    g = (delta_df.assign(abs_delta=delta_df["delta"].abs())
         .groupby("model")["abs_delta"].agg(["max", "mean"]).round(4))
    say("\nabs(live - old) prediction delta per model, over the probe set:")
    say(g.to_string())
any_zero = blocks_df["live_all_zero"] & (blocks_df["derived"] != "cationic")
say(f"\nlive one-hot blocks that are all zero for a TRAINED class: {int(any_zero.sum())}")
say("(cationic is genuinely untrained in these encoders -- a zero block there is "
    "correct behaviour and is flagged by charge_class_in_training=False)")

out = os.path.join(OUT_DIR, "01_charge_bug_verdict.txt")
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(REPORT))
print("\nreport:", out)
