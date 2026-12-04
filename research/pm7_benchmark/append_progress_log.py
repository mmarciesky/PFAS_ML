"""Append a dated section to ROUND25_PROGRESS_LOG.md.

Appends only. Nothing else in the rebuilds tree is touched.
"""
import os
import sys
import datetime
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\ROUND25_PROGRESS_LOG.md"


def fmt(x, nd=3):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "n/a"
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def build():
    P1 = pd.read_csv(os.path.join(HERE, "part1_semiempirical_error.csv"))
    P2 = pd.read_csv(os.path.join(HERE, "part2_fluorination_trend.csv"))
    today = datetime.date.today().isoformat()
    L = []
    a = L.append

    a(f"\n\n---\n\n## {today} — Is PM7 good enough to be a feature? "
      f"(`C:\\Users\\nateb\\Documents\\ML\\pm7_proof\\`)\n")
    a("Two measurements, put side by side: how much irreducible noise a "
      "semiempirical quantum property carries, and how much noise a feature can "
      "carry before it stops helping a downstream model.\n")

    a("### What was MEASURED\n")
    a("**Part 1 — semiempirical error against the \u03c9B97X-V reference**, on the "
      "molecules carrying both levels in `Data\\Neutral_table_full.csv`. The "
      "headline statistic is the scatter left after fitting "
      "`reference ~ a*semiempirical + b`, because a model absorbs offset and "
      "scale for free and only the leftover scatter destroys information.\n")
    a("| property | method | n | irreducible scatter | \u00f7 own spread | affine R\u00b2 | slope |")
    a("|---|---|---|---|---|---|---|")
    for _, r in P1.sort_values(["prop", "method"]).iterrows():
        a(f"| {r['prop']} | {r['method']} | {int(r['n'])} | "
          f"{fmt(r['resid_sd_affine'])} {r['unit']} | "
          f"{fmt(r['resid_sd_over_iqr'], 2)} | {fmt(r['r2_affine'], 3)} | "
          f"{fmt(r['slope'], 3)} |")
    a("")
    a("Reading: **dipole and BDE fail, ZPE and entropy do not.** PM7's dipole "
      "keeps an affine R\u00b2 of only ~0.48 despite a respectable-looking mean "
      "error, which is the whole point of using scatter rather than MAE. PM7's "
      "BDE error is mostly systematic (offset ~-20 kcal/mol, slope ~0.65) and "
      "still leaves ~7.3 kcal/mol of scatter. ZPE and entropy come through at "
      "affine R\u00b2 > 0.99 and are perfectly usable.\n")
    a("**GFN2-xTB fails in the same places**, and on BDE rather worse than PM7. "
      "That matters: it makes the finding a statement about semiempirical "
      "theory at this level, not about PM7 specifically.\n")

    a("**Part 2 — error versus fluorination. NEGATIVE RESULT, reported as "
      "found.** The expectation was that semiempirical error would grow with "
      "fluorine content. It does not.\n")
    a("| property | method | n | Spearman \\|resid\\| vs n_F | perm p |")
    a("|---|---|---|---|---|")
    for _, r in P2.sort_values(["prop", "method"]).iterrows():
        a(f"| {r['prop']} | {r['method']} | {int(r['n'])} | "
          f"{fmt(r['spearman_absresid_vs_nF'], 3)} | "
          f"{fmt(r['perm_p_two_sided'], 4)} |")
    a("")
    a("For PM7 BDE the correlation is **-0.29 (p ~ 0.001)** — error gets "
      "*smaller* with more fluorine, binned scatter falling ~8.7 -> ~4.6 "
      "kcal/mol. Likely explanation, offered as interpretation not measurement: "
      "the heavily fluorinated molecules here are mostly perfluoroalkyl chains "
      "and so are chemically monotonous, while the low-fluorine group is varied. "
      "**Drop the \"it will be even worse for PFAS\" line from the slide** — it "
      "is not supported by this dataset.\n")

    th_p = os.path.join(HERE, "pm7_tolerance_results.csv")
    if os.path.exists(th_p):
        TH = pd.read_csv(th_p)
        H = TH[(TH.seed_set == "holdout") & (TH.advantage_is_real)]
        a("**Part 3 — noise tolerance of the DFT features.** Baseline and model "
          "are the repo's own config A1 (Morgan r=2/2048 + 8 RDKit descriptors, "
          "RandomForest 300) — verified to reproduce the published "
          "vapour_pressure baseline RMSE 1.066 to 4 dp. Noise is Gaussian at "
          "sigma = k x (column's IQR/1.349 on train), added to train and test "
          "alike. 8 seeds: 3 development, 5 held back and used for nothing until "
          "the final numbers. Differences taken paired within seed.\n")
        a("| endpoint | group | subset | n | clean gain (MAE) | k* half | k* zero | tolerance (abs) |")
        a("|---|---|---|---|---|---|---|---|")
        for _, r in H.iterrows():
            a(f"| {r['endpoint']} | {r['group']} | {r['subset']} | "
              f"{int(r['n_test'])} | {fmt(r['clean_advantage_mae'], 4)} | "
              f"{fmt(r['k_half'], 2)} | {fmt(r['k_zero'], 2)} | "
              f"{fmt(r['abs_half'], 3)} |")
        a("")
    v_p = os.path.join(HERE, "verdict_table.csv")
    if os.path.exists(v_p):
        V = pd.read_csv(v_p)
        a("**The verdict — measured noise against measured tolerance, same units.**\n")
        a("Only the rows with a measurable clean advantage can be given a "
          "verdict; the rest are listed so the gaps are visible.\n")
        a("| endpoint | feature | subset | method | measured noise | tolerance (half) | ratio | verdict |")
        a("|---|---|---|---|---|---|---|---|")
        for _, r in V.sort_values(["endpoint", "group", "subset", "method"]).iterrows():
            a(f"| {r['endpoint']} | {r['group']} | {r['subset']} | "
              f"{r['method']} | "
              f"{fmt(r['measured_noise'], 3)} {r['measured_noise_unit']} | "
              f"{fmt(r['tol_half_abs'], 3)} | "
              f"{fmt(r.get('noise_over_tol_half'), 2)} | {r['verdict']} |")
        a("")
        a("**Headline:** on the fluorinated cell the BDE block tolerates "
          "**0.50 kcal/mol** (boiling point) to **3.50 kcal/mol** (vapour "
          "pressure) of random error before half its advantage is gone, and is "
          "worth nothing at **2.78** and **6.40** kcal/mol. PM7's measured "
          "irreducible BDE scatter is **7.29 kcal/mol** and GFN2-xTB's is "
          "**12.37**. Both are past the zero-advantage point on both endpoints: "
          "a semiempirical BDE feature would be worse than no feature.\n")

    a("### What was CITED, not measured\n")
    a("Stewart JJP, *Optimization of parameters for semiempirical methods VI*, "
      "J Mol Model 2013;19(1):1-32, doi:10.1007/s00894-012-1667-x. Read from "
      "the source, not from memory:\n")
    a("- PM7 dipole average unsigned error **1.08 D** (PM6 0.82 D). Stewart "
      "calls the PM7 result disappointing.")
    a("- PM7 heat of formation AUE **4.01 kcal/mol** on 1,366 simple organics "
      "(PM6 4.42).")
    a("- For compounds of **H, C and F only**, PM7 is **worse than PM6**: "
      "4.66 vs 3.91 kcal/mol for heats of formation, 0.026 vs 0.017 A for bond "
      "lengths. The method's own author documents fluorine as a weak spot.\n")
    a("Three figures could NOT be verified and are **not used anywhere**: a "
      "~5.5 kcal/mol PM7 organics AUE (the source says 4.01), PM7 outliers "
      "above +30 kcal/mol, and ~7.32 kcal/mol for the best semiempirical "
      "methods on ABDE12.\n")

    a("### What I am NOT claiming\n")
    a("- **Not** that PM7 is bad at everything. ZPE and the entropy term come "
      "through at affine R\u00b2 > 0.99 and would make fine features.")
    a("- **Not** that semiempirical error grows with fluorination. Measured "
      "here, it does not; for PM7 BDE it mildly shrinks. The published "
      "general-chemistry statement that PM7 struggles with H/C/F is a separate "
      "thing on a different set, and the two are not blended.")
    a("- **Not** that the direct comparison is complete. This used the molecules "
      "present at both levels in the local table; the rest of the PM7 output is "
      "on another server and was not available. `pending_server_check.py` runs "
      "the moment that file appears and will report plainly if the wider set is "
      "*tighter*, which would weaken the claim.")
    a("- **Not** that these endpoint RMSEs are the project's best numbers. The "
      "sweep uses one random forest, not the five-model blend, because the "
      "shape of the curve was the measurement.")
    a("- **Not** that the two sides of the comparison are the same population. "
      "PM7's scatter is measured on the quantum table; the tolerance is measured "
      "on the endpoint datasets. They are joined in absolute physical units, "
      "which is the weakest joint in the argument and the first place to push.")
    a("- **Not** that the DFT features are robustly valuable. Against a richer "
      "descriptor baseline (full RDKit set + MACCS, ~400 columns) the same DFT "
      "block was worth nothing on any endpoint tested, and hurt boiling point. "
      "The tolerance was therefore measured in the regime where the features "
      "look their best.")
    a("- **Not** a dipole tolerance threshold. Dipole alone does not help any "
      "endpoint tested, so there was no advantage to halve. Its measured PM7 "
      "noise is reported; the tolerance number to compare it against is missing.")
    a("- **Nothing** about how much PM7 work was done in total. Only the "
      "analysis overlap is quoted.\n")

    a("### Endpoints dropped, and why\n")
    a("- **melting_point** — the DFT block makes it worse on every cell, so "
      "there is no advantage to decay.")
    a("- **mdr1_efflux** — only the combined block helps (~4%), and it has no "
      "`run>=4` cell.")
    a("- **`run>=4 (PFAS)` cells everywhere** — 4 to 15 molecules. The "
      "percentages look dramatic and mean little, so no threshold uses them.\n")

    a("### Files\n")
    for f in sorted(os.listdir(HERE)):
        p = os.path.join(HERE, f)
        if f.startswith(("_", ".")) or f == "__pycache__":
            continue
        if os.path.isdir(p):
            a(f"- `pm7_proof\\{f}\\`")
        else:
            a(f"- `pm7_proof\\{f}`")
    a("")
    return "\n".join(L)


def main():
    text = build()
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(text)
    print(f"appended {len(text)} characters to {LOG}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
