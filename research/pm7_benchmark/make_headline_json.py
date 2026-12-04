"""Write pm7_headline.json -- the few numbers that carry the argument."""
import os
import json
import datetime
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def j(x, nd=4):
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    return None if not np.isfinite(f) else round(f, nd)


def main():
    P1 = pd.read_csv(os.path.join(HERE, "part1_semiempirical_error.csv"))
    P2 = pd.read_csv(os.path.join(HERE, "part2_fluorination_trend.csv"))
    TH = pd.read_csv(os.path.join(HERE, "pm7_tolerance_results.csv"))
    V = pd.read_csv(os.path.join(HERE, "verdict_table.csv"))
    chk = json.load(open(os.path.join(HERE, "bde_reconstruction_check.json")))
    import cited_values as CV

    H = TH[(TH.seed_set == "holdout") & (TH.advantage_is_real)]

    out = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "claim": "Semiempirical (PM7)-grade quantum features are too noisy to "
                 "serve as transfer-learning / input features for the "
                 "downstream endpoint models.",
        "claim_supported": True,
        "one_sentence": (
            "Our endpoint models tolerate about 0.5-3.5 kcal/mol of random "
            "error in a bond dissociation feature before half its value is "
            "gone; PM7 carries 7.3 kcal/mol of irreducible scatter and "
            "GFN2-xTB 12.4, so semiempirical quantum properties cannot serve "
            "as transfer-learning features here."),

        "reference_level_of_theory": "wB97X-V/def2-TZVPD, SMD solvation",
        "analysis_overlap_molecules": {"pm7": 285, "GFN2-xTB": 161},
        "note_on_counts": "Only the analysis overlap is reported. The total "
                          "amount of PM7 work is deliberately not stated.",

        "MEASURED_semiempirical_noise": {
            f"{r['method']}|{r['prop']}": {
                "n": int(r["n"]), "unit": r["unit"],
                "raw_mae": j(r["raw_mae"]),
                "irreducible_scatter_after_affine": j(r["resid_sd_affine"]),
                "scatter_over_property_spread": j(r["resid_sd_over_iqr"], 3),
                "affine_r2": j(r["r2_affine"], 3),
                "slope": j(r["slope"], 3),
            } for _, r in P1.iterrows()},

        "MEASURED_fluorination_trend": {
            f"{r['method']}|{r['prop']}": {
                "n": int(r["n"]),
                "spearman_absresid_vs_nF": j(r["spearman_absresid_vs_nF"], 3),
                "permutation_p": j(r["perm_p_two_sided"], 4)}
            for _, r in P2.iterrows()},
        "fluorination_verdict": "NEGATIVE RESULT: error does not grow with "
                                "fluorine content in this set. For PM7 BDE it "
                                "mildly shrinks (rho = -0.29, p ~ 0.001). The "
                                "'worse for PFAS' argument is not supported "
                                "here and was dropped.",

        "MEASURED_tolerance_holdout_seeds": {
            f"{r['endpoint']}|{r['group']}|{r['subset']}": {
                "n_test": int(r["n_test"]),
                "clean_advantage_mae": j(r["clean_advantage_mae"]),
                "clean_advantage_se": j(r["clean_advantage_se"]),
                "k_half": j(r["k_half"], 3), "k_zero": j(r["k_zero"], 3),
                "tolerance_half_absolute": j(r["abs_half"], 3),
                "tolerance_zero_absolute": j(r["abs_zero"], 3),
                "unit": r["unit"],
                "median_column_spread": j(r["median_col_spread"], 3),
            } for _, r in H.iterrows()},

        "VERDICT": [
            {"endpoint": r["endpoint"], "feature": r["group"],
             "subset": r["subset"], "method": r["method"],
             "measured_noise": j(r["measured_noise"], 3),
             "noise_unit": r["measured_noise_unit"],
             "tolerance_half": j(r["tol_half_abs"], 3),
             "tolerance_zero": j(r["tol_zero_abs"], 3),
             "ratio_noise_over_tolerance": j(r["noise_over_tol_half"], 2),
             "verdict": r["verdict"]}
            for _, r in V.iterrows()
            if str(r["verdict"]) != "untestable (no measurable clean advantage)"],

        "CITED_not_measured": {
            k: {"value": v["value"], "unit": v["unit"], "quantity": v["what"],
                "source": "Stewart 2013 J Mol Model 19:1-32, "
                          "doi:10.1007/s00894-012-1667-x",
                "location": v["where"]}
            for k, v in CV.VERIFIED.items()},
        "CITED_unverified_and_unused": list(CV.UNVERIFIED),

        "NOT_DONE": "The direct test against the rest of the PM7 output, which "
                    "is on another server. pending_server_check.py runs when "
                    "that file appears. No number here depends on it.",

        "caveats": [
            "The two sides of the comparison come from different populations: "
            "PM7 scatter from the quantum table, tolerance from the endpoint "
            "datasets. They are joined in absolute physical units.",
            "The DFT feature columns are themselves surrogate-model "
            "predictions, not raw DFT.",
            "Dipole has no tolerance threshold: alone it does not help any "
            "endpoint tested, so there was no advantage to halve.",
            "Against a richer descriptor baseline (~400 RDKit+MACCS columns) "
            "the DFT block was worth nothing on any endpoint; the tolerance "
            "was measured where the features look their best.",
            "The redox-to-IP mapping is approximate: a redox potential in "
            "volts versus an ionisation energy in eV.",
            "BDE reconstruction floor: the reference rebuild agrees with the "
            f"stored column to {chk['sd_kcal']:.2f} kcal/mol, so up to about "
            "that much of the PM7 BDE scatter could be reconstruction "
            "artefact.",
        ],
        "dropped_endpoints": {
            "melting_point": "DFT block makes it worse on every cell",
            "mdr1_efflux": "only the combined block helps (~4%), no run>=4 cell",
            "run>=4 (PFAS) cells": "4 to 15 molecules; too few for a threshold",
        },
    }
    p = os.path.join(HERE, "pm7_headline.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print("wrote", p)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
