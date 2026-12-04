"""
figures.py -- every PNG in this analysis.

Style rules applied, deliberately and by hand (this machine has no access to the
plotting helpers that live with Claude's figure skill, so the rules are written
out here rather than imported):

  * sized for projection: ~7 in wide, base font 18 pt, nothing below 16 pt
  * two colours only, safe under deuteranopia: deep blue #1f4e79 and brick
    #c0504d. Grey #595959 for reference lines and annotation
  * every axis label carries its unit
  * wherever a mean is drawn, its spread is drawn with it
  * no gridlines behind data, no boxes round legends, no decoration that is not
    a number or a label
  * n is stated in every panel that summarises molecules
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figures")
os.makedirs(FIGS, exist_ok=True)

BLUE = "#1f4e79"
RED = "#c0504d"
GREY = "#595959"
LIGHT = "#bfbfbf"

BASE, SMALL = 18, 16


def style():
    plt.rcParams.update({
        "font.size": BASE,
        "axes.titlesize": BASE,
        "axes.labelsize": BASE,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "lines.linewidth": 2.2,
        "axes.linewidth": 1.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
    })


UNIT_LABEL = {"dipole": "dipole (D)",
              "bde": "BDE (kcal/mol)",
              "ip_vert": "Vertical ionisation potential (eV)",
              "ea_vert": "Vertical electron affinity (eV)",
              "zpe": "Zero-point energy (kcal/mol)",
              "entropy": "Entropy term (kcal/mol)"}

PROP_SHORT = {"dipole": "Dipole", "bde": "BDE", "ip_vert": "IP (vert.)",
              "ea_vert": "EA (vert.)", "zpe": "ZPE", "entropy": "Entropy"}


# --------------------------------------------------------------- figure 1

def fig1_parity(PAIR, P1, out="fig1_pm7_vs_dft_parity.png"):
    """PM7 against DFT for the two properties that matter most as features."""
    style()
    props = ["dipole", "bde"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.0))
    for ax, prop in zip(axes, props):
        t = PAIR[(PAIR["prop"] == prop) & (PAIR.method == "pm7")]
        r = P1[(P1["prop"] == prop) & (P1.method == "pm7")].iloc[0]
        x, y = t.test.to_numpy(float), t.ref.to_numpy(float)
        lo = min(x.min(), y.min())
        hi = max(x.max(), y.max())
        pad = 0.06 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GREY,
                lw=1.6, ls="--", zorder=1, label="1:1")
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, r.slope * xs + r.intercept, color=RED, lw=2.4, zorder=2,
                label="best-fit affine")
        ax.scatter(x, y, s=26, color=BLUE, alpha=0.55, linewidths=0, zorder=3)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("PM7  " + UNIT_LABEL[prop])
        ax.set_ylabel("ωB97X-V  " + UNIT_LABEL[prop])
        ax.set_title(f"{PROP_SHORT[prop]}   n = {int(r.n)}", loc="left")
        txt = (f"scatter after affine fit\n"
               f"{r.resid_sd_affine:.2f} {r.unit}\n"
               f"R² = {r.r2_affine:.2f}")
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left",
                fontsize=SMALL, color=GREY)
        ax.legend(loc="lower right")
    fig.tight_layout()
    p = os.path.join(FIGS, out)
    fig.savefig(p)
    plt.close(fig)
    return p


# --------------------------------------------------------------- figure 2

def fig2_both_methods(P1, out="fig2_irreducible_noise.png"):
    """The scale-relative irreducible noise, both semiempirical methods."""
    style()
    order = ["zpe", "entropy", "ip_vert", "ea_vert", "bde", "dipole"]
    order = [p for p in order if p in set(P1["prop"])]
    fig, ax = plt.subplots(figsize=(12.0, 6.4))
    w = 0.38
    xs = np.arange(len(order))
    for off, meth, col in ((-w / 2, "pm7", BLUE), (w / 2, "GFN2-xTB", RED)):
        v, ns = [], []
        for p in order:
            s = P1[(P1["prop"] == p) & (P1.method == meth)]
            v.append(float(s.resid_sd_over_iqr.iloc[0]) if len(s) else np.nan)
            ns.append(int(s.n.iloc[0]) if len(s) else 0)
        ax.bar(xs + off, v, width=w, color=col, label=meth)
        for xi, vi, ni in zip(xs + off, v, ns):
            if np.isfinite(vi):
                ax.text(xi, vi + 0.015, f"{vi:.2f}", ha="center", va="bottom",
                        fontsize=SMALL, color=col)
    ax.axhline(0.5, color=GREY, ls="--", lw=1.6)
    # placed over the two low bars, which is the only empty region at this height
    ax.text(-0.42, 0.47, "half the property's own spread", ha="left",
            va="top", fontsize=SMALL, color=GREY)
    ax.set_xticks(xs)
    nlab = []
    for p in order:
        s = P1[P1["prop"] == p]
        nlab.append(f"{PROP_SHORT[p]}\nn = {int(s.n.min())}–{int(s.n.max())}"
                    if s.n.min() != s.n.max() else
                    f"{PROP_SHORT[p]}\nn = {int(s.n.min())}")
    ax.set_xticklabels(nlab)
    ax.set_ylabel("Irreducible scatter\n(÷ property's own spread)")
    ax.set_title("Scatter left after the best affine correction\n"
                 "↓ lower = more usable as a feature", loc="left")
    ax.set_ylim(0, max(1.0, np.nanmax(P1.resid_sd_over_iqr) * 1.18))
    ax.legend(loc="upper left")
    fig.tight_layout()
    p = os.path.join(FIGS, out)
    fig.savefig(p)
    plt.close(fig)
    return p


# --------------------------------------------------------------- figure 3

def fig3_fluorination(PAIR, P1, BINS, P2, out="fig3_error_vs_fluorination.png"):
    """Does the residual widen with fluorine content? Measured, not assumed."""
    style()
    props = ["bde", "dipole"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.0))
    for ax, prop in zip(axes, props):
        t = PAIR[(PAIR["prop"] == prop) & (PAIR.method == "pm7")]
        r = P1[(P1["prop"] == prop) & (P1.method == "pm7")].iloc[0]
        x = t.nF.to_numpy(float)
        resid = t.ref.to_numpy(float) - (r.slope * t.test.to_numpy(float) + r.intercept)
        ax.axhline(0, color=GREY, lw=1.2)
        ax.scatter(x, resid, s=26, color=BLUE, alpha=0.45, linewidths=0)
        b = BINS[(BINS["prop"] == prop) & (BINS.method == "pm7")]
        if len(b):
            ax.errorbar(b.nF_median, np.zeros(len(b)), yerr=b.resid_sd,
                        fmt="o", color=RED, ms=9, capsize=7, lw=2.6, zorder=5)
            ax.text(0.03, 0.17, "red bars: scatter within a fluorination bin "
                                "(±1 SD)", transform=ax.transAxes,
                    va="bottom", ha="left", fontsize=SMALL, color=RED)
        s2 = P2[(P2["prop"] == prop) & (P2.method == "pm7")]
        ax.set_xlabel("Number of fluorine atoms")
        ax.set_ylabel(f"PM7 residual ({r.unit})")
        ttl = f"{PROP_SHORT[prop]}   n = {int(r.n)}"
        ax.set_title(ttl, loc="left")
        if len(s2):
            rho = float(s2.spearman_absresid_vs_nF.iloc[0])
            pv = float(s2.perm_p_two_sided.iloc[0])
            ax.text(0.03, 0.04,
                    f"Spearman |residual| vs n$_F$\nρ = {rho:+.2f},  p = {pv:.3f}",
                    transform=ax.transAxes, va="bottom", ha="left",
                    fontsize=SMALL, color=GREY)
    fig.tight_layout()
    p = os.path.join(FIGS, out)
    fig.savefig(p)
    plt.close(fig)
    return p


# --------------------------------------------------------------- figure 4

def fig4_tolerance(CU, R, TH, P1, group="bde", subset="fluorinated",
                   seed_set="holdout", out="fig4_tolerance_curve.png"):
    """THE closing figure: tolerance curve with the measured PM7 noise on it."""
    style()
    eps = sorted(CU[(CU.group == group) & (CU.subset == subset) &
                    (CU.seed_set == seed_set)].endpoint.unique())
    if not eps:
        return None
    noise_pm7 = float(P1[(P1["prop"] == "bde") & (P1.method == "pm7")]
                      .resid_sd_affine.iloc[0])
    noise_xtb = float(P1[(P1["prop"] == "bde") & (P1.method == "GFN2-xTB")]
                      .resid_sd_affine.iloc[0])
    fig, axes = plt.subplots(1, len(eps), figsize=(7.4 * len(eps), 6.6),
                             squeeze=False)
    for ax, ep in zip(axes[0], eps):
        C = CU[(CU.endpoint == ep) & (CU.group == group) &
               (CU.subset == subset) & (CU.seed_set == seed_set)].sort_values("k")
        th = TH[(TH.endpoint == ep) & (TH.group == group) &
                (TH.subset == subset) & (TH.seed_set == seed_set)]
        spread = float(th.median_col_spread.iloc[0]) if len(th) else np.nan
        ctrl = R[(R.endpoint == ep) & (R.group == "control") &
                 (R.subset == subset)]
        ctrl = ctrl[ctrl.seed.isin(
            [100, 101, 102, 103, 104] if seed_set == "holdout" else [0, 1, 2])]
        cm, cs = float(ctrl.mae.mean()), float(ctrl.mae.std(ddof=1))
        # advantage -> model MAE, so the y-axis is the quantity people care about
        xs = C.k.to_numpy(float) * spread
        mae = cm - C.adv.to_numpy(float)
        err = C.adv_se.to_numpy(float)
        unit = R[R.endpoint == ep].unit.iloc[0]
        ax.axhspan(cm - cs, cm + cs, color=LIGHT, alpha=0.6, zorder=0)
        ax.axhline(cm, color=GREY, ls="--", lw=1.8, zorder=1,
                   label="no DFT features")
        ax.fill_between(xs, mae - err, mae + err, color=BLUE, alpha=0.22,
                        zorder=2, linewidth=0)
        ax.plot(xs, mae, "o-", color=BLUE, ms=8, zorder=3,
                label="with BDE features")
        # the axis is widened so BOTH measured noise levels fit on it as lines;
        # an off-scale arrow would make the comparison harder to read, which is
        # the one thing this figure exists to make easy
        ax.set_xlim(-0.03 * noise_xtb, max(xs.max(), noise_xtb) * 1.10)
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y, hi_y + 0.14 * (hi_y - lo_y))
        for nv, col, lab in ((noise_pm7, RED, "PM7"),
                             (noise_xtb, "#7f2f2d", "GFN2-xTB")):
            ax.axvline(nv, color=col, lw=2.6, zorder=4)
            ax.text(nv, ax.get_ylim()[1], f" {lab}\n measured",
                    color=col, va="top", ha="left", fontsize=SMALL)
        n = int(C.n_seeds.iloc[0])
        ntest = int(th.n_test.iloc[0]) if len(th) else 0
        ax.set_xlabel("Random error added to each\nBDE feature (kcal/mol)")
        ax.set_ylabel(f"MAE, fluorinated set ({unit})")
        ax.set_title(f"{ep.replace('_', ' ')}\n"
                     f"n = {ntest} molecules, {n} held-back seeds", loc="left")
        ax.legend(loc="lower right")
    fig.tight_layout(w_pad=4.0)
    p = os.path.join(FIGS, out)
    fig.savefig(p)
    plt.close(fig)
    return p


def main():
    PAIR = pd.read_csv(os.path.join(HERE, "paired_values.csv"))
    P1 = pd.read_csv(os.path.join(HERE, "part1_semiempirical_error.csv"))
    P2 = pd.read_csv(os.path.join(HERE, "part2_fluorination_trend.csv"))
    BINS = pd.read_csv(os.path.join(HERE, "part2_fluorination_bins.csv"))
    made = [fig1_parity(PAIR, P1), fig2_both_methods(P1),
            fig3_fluorination(PAIR, P1, BINS, P2)]
    cu = os.path.join(HERE, "tolerance_curves.csv")
    if os.path.exists(cu):
        CU = pd.read_csv(cu)
        R = pd.read_csv(os.path.join(HERE, "sweep_raw.csv"))
        TH = pd.read_csv(os.path.join(HERE, "pm7_tolerance_results.csv"))
        made.append(fig4_tolerance(CU, R, TH, P1))
    for m in made:
        print("wrote", m)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
