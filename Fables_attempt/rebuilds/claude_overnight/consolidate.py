"""Consolidate every tier into the tables the final report needs.
Read-only over results/; writes only into claude_overnight/."""
import os, glob, json
import pandas as pd, numpy as np

ROOT = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
RES = os.path.join(ROOT, "results")
MINE = os.path.join(ROOT, "claude_overnight", "results")
OUT = os.path.join(ROOT, "claude_overnight")
pd.set_option("display.width", 250)


def rmse_of(df, model, subset):
    r = df[(df.model == model) & (df.subset == subset)]
    return float(r.rmse.iloc[0]) if len(r) and pd.notna(r.rmse.iloc[0]) else np.nan


def n_of(df, subset):
    r = df[df.subset == subset]
    return int(r.n.iloc[0]) if len(r) else 0


# ---------------------------------------------------------------- perfeat
print("=" * 78)
print("PER-FEATURE ABLATION -- each DFT feature alone at GNN readout")
print("=" * 78)
feats = ["logKow", "logKaw", "dipole", "gap_neutral", "gap_anionic",
         "oxidation", "reduction"]
rows = []
for f in sorted(glob.glob(os.path.join(RES, "*_perfeat.csv"))):
    ep = os.path.basename(f).replace("_perfeat.csv", "")
    d = pd.read_csv(f)
    for tier in ["all", "fluorinated", "run>=4 (PFAS)"]:
        base = rmse_of(d, "gnn", tier)
        if not np.isfinite(base):
            continue
        rec = dict(endpoint=ep, tier=tier, n=n_of(d, tier), gnn=round(base, 4))
        best, bestf = base, "gnn"
        for ft in feats:
            v = rmse_of(d, f"gnn+{ft}", tier)
            rec[ft] = round(100 * (v - base) / base, 1) if np.isfinite(v) else np.nan
            if np.isfinite(v) and v < best:
                best, bestf = v, ft
        rec["best_arm"] = bestf
        rec["best_gain_pct"] = round(100 * (best - base) / base, 1)
        rows.append(rec)
P = pd.DataFrame(rows)
if len(P):
    P.to_csv(os.path.join(OUT, "PERFEAT_SUMMARY.csv"), index=False)
    for tier in ["all", "fluorinated", "run>=4 (PFAS)"]:
        g = P[P.tier == tier]
        if not len(g):
            continue
        print(f"\n--- {tier} (pct change vs plain gnn; positive = WORSE) ---")
        print(g.drop(columns=["tier"]).to_string(index=False))
    print("\n--- how often does any single feature beat plain gnn? ---")
    for tier in ["all", "fluorinated", "run>=4 (PFAS)"]:
        g = P[P.tier == tier]
        if not len(g):
            continue
        helped = (g.best_gain_pct < 0).sum()
        print(f"  {tier:16s}: plain gnn beaten on {helped}/{len(g)} endpoints; "
              f"median best-arm gain {g.best_gain_pct.median():+.1f}%")
    print("\n--- per-feature median pct across endpoints ---")
    for tier in ["all", "fluorinated"]:
        g = P[P.tier == tier]
        if not len(g):
            continue
        med = g[feats].median().round(1).sort_values()
        print(f"  {tier}: " + "  ".join(f"{k}={v:+.1f}" for k, v in med.items()))


# ------------------------------------------- my tier vs everything else
print("\n" + "=" * 78)
print("PLATFORM COMPARISON -- best per model class, by endpoint and tier")
print("=" * 78)

GA = pd.read_csv(os.path.join(RES, "GNN_ALL.csv"))
try:
    XS = pd.read_csv(os.path.join(RES, "CROSS_ENDPOINT_SUMMARY.csv"))
except Exception:
    XS = None
try:
    REP = pd.read_csv(os.path.join(RES, "REPRODUCTION.csv"))
except Exception:
    REP = None

rows = []
for f in sorted(glob.glob(os.path.join(MINE, "*_claude.csv"))):
    ep = os.path.basename(f).replace("_claude.csv", "")
    mine = pd.read_csv(f)
    g = GA[GA.endpoint == ep]
    for tier in ["all", "fluorinated", "run>=4 (PFAS)"]:
        md = mine[mine.subset == tier].dropna(subset=["rmse"])
        if not len(md):
            continue
        bi = md.rmse.idxmin()
        rec = dict(endpoint=ep, tier=tier, n=int(md.loc[bi, "n"]),
                   mine_best=round(float(md.loc[bi, "rmse"]), 4),
                   mine_arm=md.loc[bi, "model"].replace("claude_", ""),
                   mine_blend=round(float(
                       md[md.model == "claude_blend"].rmse.iloc[0]), 4)
                   if (md.model == "claude_blend").any() else np.nan)
        gt = g[g.subset == tier].dropna(subset=["rmse"])
        if len(gt):
            rec["gnn_plain"] = round(rmse_of(gt, "gnn", tier), 4)
            bj = gt.rmse.idxmin()
            rec["gnn_best"] = round(float(gt.loc[bj, "rmse"]), 4)
            rec["gnn_best_arm"] = gt.loc[bj, "model"]
        if XS is not None:
            x = XS[(XS.endpoint == ep) & (XS.subset == tier)]
            if len(x):
                rec["classical_C"] = round(float(x.best_C.iloc[0]), 4)
        rows.append(rec)
C = pd.DataFrame(rows)
if len(C):
    for col_a, col_b, name in [("mine_best", "gnn_best", "gnn_best_vs_mine_pct"),
                               ("mine_best", "gnn_plain", "gnn_plain_vs_mine_pct")]:
        if col_b in C.columns:
            C[name] = (100 * (C[col_b] - C[col_a]) / C[col_a]).round(1)
    C.to_csv(os.path.join(OUT, "PLATFORM_COMPARISON.csv"), index=False)
    for tier in ["fluorinated", "all", "run>=4 (PFAS)"]:
        g = C[C.tier == tier]
        if not len(g):
            continue
        print(f"\n--- {tier} "
              f"(negative pct = GNN better than my open-source best) ---")
        print(g.drop(columns=["tier"]).to_string(index=False))
    if "gnn_best_vs_mine_pct" in C.columns:
        print("\n--- who wins, by tier ---")
        for tier in ["fluorinated", "all", "run>=4 (PFAS)"]:
            g = C[C.tier == tier].dropna(subset=["gnn_best_vs_mine_pct"])
            if not len(g):
                continue
            gw = (g.gnn_best_vs_mine_pct < 0).sum()
            print(f"  {tier:16s}: GNN best wins {gw}/{len(g)}; "
                  f"median {g.gnn_best_vs_mine_pct.median():+.1f}%  |  "
                  f"plain gnn wins "
                  f"{(g.gnn_plain_vs_mine_pct < 0).sum()}/{len(g)}, "
                  f"median {g.gnn_plain_vs_mine_pct.median():+.1f}%")
if REP is not None:
    print("\n--- published reference points (REPRODUCTION.csv) ---")
    print(REP.to_string(index=False))
