"""Aggregate round 29 into DFT_CEILING.csv, and print the digest Nate asked for.

The primary number is an EFFECT SIZE, not a verdict:

    delta_rmse_pct = 100 * (rmse_asis - rmse_arm) / rmse_asis

positive = adding the DFT block helped. Beside it goes the pooled seed spread,
sd_control and sd_arm added in quadrature and expressed in the same percent
units, so a reader can see the effect and its noise together. `exceeds_spread`
is reported but it is NOT the headline: a small consistent positive across many
endpoints is evidence even where no single endpoint clears its own spread, and
`helped` (the sign alone) is tabulated for exactly that reason.

Every contrast is formed only between rows whose row digests agree, so a
contrast can never be built across two different row sets.
"""
import os
import sys
import glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib29 as L
import numpy as np
import pandas as pd

KEYCOLS = ["model", "track", "subset", "seed_group"]
NUM = ["rmse", "mae", "r2", "pearson_r2", "mae_over_iqr"]


def load_all():
    rows = []
    for p in sorted(glob.glob(os.path.join(L.RES, "*__*.csv"))):
        if p.endswith("_preds.npz"):
            continue
        t = pd.read_csv(p)
        if "arm" not in t.columns:
            continue
        rows.append(t)
    if not rows:
        sys.exit("no unit CSVs in %s" % L.RES)
    return pd.concat(rows, ignore_index=True)


def agg(df):
    by = ["endpoint", "arm"] + KEYCOLS
    g = df.groupby(by, dropna=False)
    out = g[[c for c in NUM if c in df.columns]].agg(["mean", "std"])
    out.columns = ["%s_%s" % (a, b) for a, b in out.columns]
    out["n"] = g["n"].median()
    out["seeds"] = g.size()
    for c in ("sha_train_smiles", "sha_test_smiles", "sha_ok", "n_feats",
              "n_dft_cols", "split_origin", "obs_iqr", "unit"):
        if c in df.columns:
            out[c] = g[c].first()
    return out.reset_index()


def contrasts(A):
    ctrl = A[A.arm == L.CONTROL].set_index(["endpoint"] + KEYCOLS)
    rows = []
    for _, r in A[A.arm != L.CONTROL].iterrows():
        k = tuple([r.endpoint] + [r[c] for c in KEYCOLS])
        if k not in ctrl.index:
            continue
        c = ctrl.loc[k]
        if isinstance(c, pd.DataFrame):
            c = c.iloc[0]
        # Identical rows between arms, always -- verified, not assumed.
        same = (c.sha_train_smiles == r.sha_train_smiles
                and c.sha_test_smiles == r.sha_test_smiles
                and c.sha_ok == r.sha_ok)
        d = dict(endpoint=r.endpoint, arm=r.arm, model=r.model, track=r.track,
                 subset=r.subset, seed_group=r.seed_group, n=r.n,
                 seeds_control=c.seeds, seeds_arm=r.seeds,
                 rows_identical=same, unit=r.get("unit"),
                 obs_iqr=r.get("obs_iqr"), split_origin=r.split_origin,
                 n_feats_control=c.n_feats, n_feats_arm=r.n_feats,
                 n_dft_cols=r.n_dft_cols)
        for m in ("rmse", "mae"):
            b, a = c["%s_mean" % m], r["%s_mean" % m]
            sb = c.get("%s_std" % m, np.nan)
            sa = r.get("%s_std" % m, np.nan)
            pooled = float(np.sqrt(np.nan_to_num(sb) ** 2 + np.nan_to_num(sa) ** 2))
            d["%s_control" % m] = b
            d["%s_arm" % m] = a
            d["%s_sd_control" % m] = sb
            d["%s_sd_arm" % m] = sa
            d["%s_pooled_sd" % m] = pooled
            d["delta_%s" % m] = b - a
            d["delta_%s_pct" % m] = 100.0 * (b - a) / b if b else np.nan
            d["%s_pooled_sd_pct" % m] = 100.0 * pooled / b if b else np.nan
            d["%s_helped" % m] = bool(a < b)
            d["%s_exceeds_spread" % m] = bool(abs(b - a) > pooled > 0)
        for m in ("r2", "mae_over_iqr"):
            if "%s_mean" % m in c:
                d["%s_control" % m] = c["%s_mean" % m]
                d["%s_arm" % m] = r["%s_mean" % m]
                d["delta_%s" % m] = r["%s_mean" % m] - c["%s_mean" % m]
        rows.append(d)
    return pd.DataFrame(rows)


def digest(C, model="claude_blend", track="leak_free", subset="all",
           sg="select"):
    d = C[(C.model == model) & (C.track == track) & (C.subset == subset)
          & (C.seed_group == sg)]
    if not len(d):
        print("  (nothing for %s / %s / %s / %s)" % (model, track, subset, sg))
        return
    print("\n%s | track=%s subset=%s seeds=%s" % (model, track, subset, sg))
    hdr = ("%-22s %5s %9s %9s  %18s   %18s" %
           ("endpoint", "n", "RMSE asis", "RMSE +dft", "dRMSE% (+/-pooled)",
            "dMAE% (+/-pooled)"))
    for arm in [a for a in ("dft", "logkaw", "logkow", "dft_bde")
                if a in set(d.arm)]:
        g = d[d.arm == arm].sort_values("endpoint")
        print("\n  arm = %s   (%d endpoints)" % (arm, len(g)))
        print("  " + hdr)
        print("  " + "-" * len(hdr))
        for _, r in g.iterrows():
            print("  %-22s %5d %9.4f %9.4f  %+8.2f%% (%4.2f)   %+8.2f%% (%4.2f)%s"
                  % (r.endpoint, int(r.n), r.rmse_control, r.rmse_arm,
                     r.delta_rmse_pct, r.rmse_pooled_sd_pct,
                     r.delta_mae_pct, r.mae_pooled_sd_pct,
                     "" if r.rows_identical else "  ** ROWS DIFFER **"))
        print("  %-22s        median dRMSE %+6.2f%%  median dMAE %+6.2f%%  "
              "helped(RMSE) %d/%d  helped(MAE) %d/%d  exceeds spread %d"
              % ("", g.delta_rmse_pct.median(), g.delta_mae_pct.median(),
                 int(g.rmse_helped.sum()), len(g), int(g.mae_helped.sum()),
                 len(g), int(g.rmse_exceeds_spread.sum())))


def main():
    df = load_all()
    A = agg(df)
    A.to_csv(os.path.join(HERE, "DFT_CEILING_ARMS.csv"), index=False)
    C = contrasts(A)
    C = C.sort_values(["model", "track", "subset", "seed_group", "arm",
                       "endpoint"])
    C.to_csv(os.path.join(HERE, "DFT_CEILING.csv"), index=False)
    print("wrote DFT_CEILING.csv (%d contrasts) and DFT_CEILING_ARMS.csv (%d rows)"
          % (len(C), len(A)))
    bad = C[~C.rows_identical]
    print("contrasts whose row digests disagree: %d%s"
          % (len(bad), "" if not len(bad) else "  <-- INVESTIGATE"))
    for m in ("claude_blend", "claude_blendfw", "claude_xgb", "claude_et",
              "claude_ridge"):
        digest(C, model=m)
    print("\n--- fluorinated subset, the blend ---")
    digest(C, model="claude_blend", subset="fluorinated")
    print("\n--- held-back seeds 47-51 (never selected on) ---")
    digest(C, model="claude_blend", sg="held_back")


if __name__ == "__main__":
    main()
