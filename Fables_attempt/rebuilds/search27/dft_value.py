"""What is the DFT feature block actually worth, and against WHICH baseline?

This is the question search 27 exists to settle. For every endpoint and every
model in the zoo it forms three paired contrasts -- same model, same seed, same
split, same rows, the DFT block the ONLY thing that changes:

    delta_struct = MAE(morgan)        - MAE(morgan_dft)
    delta_weak   = MAE(morgan_d8)     - MAE(morgan_d8_dft)
    delta_rich   = MAE(rich)          - MAE(rich_dft)

Positive = the DFT block helped. The percentages are relative to the control
in that contrast, so delta_weak of +15% means what the earlier analysis meant
by "15-20% MAE gain against the weak baseline".

Stage 1 is a single seed, so a delta here has NO error bar and is a screen
signal only. Where Stage 2 has run the same contrast at ten seeds,
STAGE2_CONFIRM.csv carries the spread and that is the number to quote.
Writes DFT_VALUE.csv (per endpoint x model x subset) and a per-endpoint digest.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import numpy as np
import pandas as pd

CONTRASTS = [("struct", "morgan", "morgan_dft"),
             ("weak", "morgan_d8", "morgan_d8_dft"),
             ("rich", "rich", "rich_dft")]
SCREEN = os.path.abspath(os.path.join(L.RES, "..", "STAGE1_SCREEN.csv"))


def main():
    df = pd.read_csv(SCREEN)
    df = df[df.track == "leak_free"]
    rows = []
    for (k, sub, model), d in df.groupby(["endpoint", "subset", "model"]):
        m = {r.feature_set: r for _, r in d.iterrows()}
        for tag, base, withdft in CONTRASTS:
            if base not in m or withdft not in m:
                continue
            b, w = m[base], m[withdft]
            if not (np.isfinite(b.mae) and np.isfinite(w.mae)):
                continue
            rows.append(dict(
                endpoint=k, subset=sub, model=model, contrast=tag,
                control_feature_set=base, dft_feature_set=withdft, n=b.n,
                mae_control=b.mae, mae_with_dft=w.mae,
                delta_mae=b.mae - w.mae,
                delta_pct=100.0 * (b.mae - w.mae) / b.mae if b.mae else np.nan,
                mae_over_iqr_control=b.mae_over_iqr,
                mae_over_iqr_with_dft=w.mae_over_iqr,
                rmse_control=b.rmse, rmse_with_dft=w.rmse,
                source_file="STAGE1_SCREEN.csv"))
    t = pd.DataFrame(rows)
    out = os.path.abspath(os.path.join(L.RES, "..", "DFT_VALUE.csv"))
    t.to_csv(out, index=False)
    print("wrote %s (%d contrasts)" % (out, len(t)))

    # digest: the fluorinated subset where it exists, else all
    print("\nDFT block value, fluorinated subset where n>=10 else all tier")
    print("(median over the model zoo; + means the DFT block helped)\n")
    hdr = "%-22s %6s  %18s %18s %18s" % (
        "endpoint", "n", "vs morgan", "vs morgan+8desc", "vs rich+MACCS")
    print(hdr)
    print("-" * len(hdr))
    dig = []
    for k, d in t.groupby("endpoint"):
        f = d[d.subset == "fluorinated"]
        sub = "fluorinated" if len(f) and f.n.max() >= 10 else "all"
        d = d[d.subset == sub]
        line, rec = [], dict(endpoint=k, subset=sub, n=int(d.n.max()))
        for tag, _, _ in CONTRASTS:
            g = d[d.contrast == tag]
            if not len(g):
                line.append("%18s" % "-")
                continue
            med = g.delta_pct.median()
            best = g.delta_pct.max()
            nhelp = int((g.delta_pct > 0).sum())
            rec["median_pct_%s" % tag] = med
            rec["best_pct_%s" % tag] = best
            rec["models_helped_%s" % tag] = nhelp
            rec["models_%s" % tag] = len(g)
            line.append("%+7.1f%% (%d/%d)" % (med, nhelp, len(g)))
        print("%-22s %6d  %18s %18s %18s" % (k, rec["n"], *(
            [x if isinstance(x, str) else x for x in line] + ["-"] * (3 - len(line)))))
        dig.append(rec)
    D = pd.DataFrame(dig)
    D.to_csv(os.path.abspath(os.path.join(L.RES, "..", "DFT_VALUE_digest.csv")),
             index=False)
    print("\npooled over endpoints (median of the per-endpoint medians):")
    for tag, _, _ in CONTRASTS:
        c = "median_pct_%s" % tag
        if c in D:
            print("  %-8s %+6.2f%%   endpoints where the median model improved: %d/%d"
                  % (tag, D[c].median(), int((D[c] > 0).sum()), D[c].notna().sum()))


if __name__ == "__main__":
    main()
