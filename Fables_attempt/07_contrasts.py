"""
07_contrasts.py  --  The three comparisons, done properly.

Step 06 compared your features against a plain baseline. That comparison has a
confound I should have seen before running it: adding six columns to a tree
model costs something even when the columns are worthless. The trees spend
splits on them. So "baseline + six real columns" versus "baseline" mixes two
effects -- the information the columns carry, and the price of carrying them.

The null arm separates them. Shuffled columns have the same shape, the same
marginal distribution, and zero information. So:

    null - baseline   =  the price of six extra columns      (dilution)
    treat - null      =  the information in your six columns (the real question)
    treat - baseline  =  both at once                        (what 06 reported)

The middle one is the answer. This script computes all three from the
per-molecule errors step 06 already saved, so nothing is refitted.

It also fixes the leak test. A null arm that comes out WORSE is expected. Only
a null arm that comes out BETTER means something leaks.

Writes reports/07_contrasts.txt and mde/contrasts.csv
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt")
N_BOOT = 20000
LABEL_NOISE_MAE = 0.243

LINES = []
def say(s=""):
    print(s, flush=True)
    LINES.append(str(s))


def boot(delta, clusters, seed=7, n=N_BOOT):
    """Paired cluster bootstrap of the mean difference."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    by = [np.where(clusters == c)[0] for c in uniq]
    sizes = np.array([len(b) for b in by])
    flat = np.concatenate(by)
    offs = np.concatenate([[0], np.cumsum(sizes)])
    sums = np.array([delta[b].sum() for b in by])
    out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        out[i] = sums[pick].sum() / sizes[pick].sum()
    return out


def describe(name, delta, clusters, lower_is_better=True):
    b = boot(delta, clusters)
    mean = float(delta.mean())
    se = float(b.std(ddof=1))
    lo, hi = np.percentile(b, [2.5, 97.5])
    p_help = float((b < 0).mean())
    return dict(contrast=name, mean=mean, se=se, ci_lo=lo, ci_hi=hi,
                mde=2.8 * se, p_help=p_help)


rows = []
for f in sorted((HERE / "mde").glob("per_molecule_*.csv")):
    setname = f.stem.replace("per_molecule_", "")
    d = pd.read_csv(f)
    cl = d["cluster"].to_numpy()
    n, nc = len(d), d["cluster"].nunique()

    say("=" * 76)
    say(f"{setname}    n={n}  clusters={nc}")
    say("=" * 76)
    say(f"  MAE baseline   {d['ae_base'].mean():.4f}")
    say(f"  MAE treatment  {d['ae_treat'].mean():.4f}   (baseline + your 6 DFT properties)")
    say(f"  MAE null       {d['ae_null'].mean():.4f}   (baseline + the same 6, shuffled)")
    say(f"  label floor    {LABEL_NOISE_MAE:.4f}   "
        f"-> headroom above floor {d['ae_base'].mean()-LABEL_NOISE_MAE:+.4f}")
    say()

    c_dilute = describe("null - baseline  (dilution cost)",
                        d["ae_null"].to_numpy() - d["ae_base"].to_numpy(), cl)
    c_info   = describe("treat - null     (INFORMATION)",
                        d["ae_treat"].to_numpy() - d["ae_null"].to_numpy(), cl)
    c_both   = describe("treat - baseline (both effects)",
                        d["ae_treat"].to_numpy() - d["ae_base"].to_numpy(), cl)

    for c in (c_dilute, c_info, c_both):
        say(f"  {c['contrast']:36s} {c['mean']:+.4f}  "
            f"95% CI [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}]  SE {c['se']:.4f}")
    say()

    leak = c_dilute["ci_hi"] < 0
    say(f"  leak test (does the NULL arm improve on baseline?)   "
        f"{'FAIL -- it does, something leaks' if leak else 'PASS'}")
    say()

    mde = c_info["mde"]
    eff = c_info["mean"]
    say(f"  >>> MDE for the information question    {mde:.4f} MAE units "
        f"({100*mde/d['ae_base'].mean():.1f}% of baseline)")
    say(f"  >>> measured information effect         {eff:+.4f} MAE units")
    say(f"      95% CI                              "
        f"[{c_info['ci_lo']:+.4f}, {c_info['ci_hi']:+.4f}]")
    say(f"      P(your features beat shuffled)      {c_info['p_help']:.3f}")

    if eff < 0 and abs(eff) >= mde:
        v = "SIGNAL: features beat their own shuffled copies by more than the floor"
    elif eff > 0 and eff >= mde:
        v = "features do WORSE than shuffled copies -- check the feature build"
    elif c_info["ci_hi"] < 0:
        v = "SIGNAL but small: CI excludes zero, effect under the 80%-power floor"
    else:
        v = "NO SIGNAL: effect indistinguishable from shuffled features"
    say(f"      verdict                             {v}")
    say()
    say(f"      what this set could have found: an improvement of {mde:.4f} "
        f"({100*mde/d['ae_base'].mean():.1f}%) or larger")
    say()

    for c in (c_dilute, c_info, c_both):
        rows.append(dict(set=setname, n=n, clusters=nc,
                         mae_base=d["ae_base"].mean(), **c))

out = pd.DataFrame(rows)
out.to_csv(HERE / "mde" / "contrasts.csv", index=False)

say("=" * 76)
say("INFORMATION CONTRAST ACROSS SETS  (treat - null; negative = your features help)")
say("=" * 76)
say(f"  {'set':22s} {'n':>6} {'clus':>5} {'MAE_base':>9} {'MDE':>8} {'effect':>9} "
    f"{'CI_lo':>9} {'CI_hi':>9} {'P':>6}")
for _, r in out[out["contrast"].str.startswith("treat - null")].iterrows():
    say(f"  {r['set']:22s} {int(r['n']):>6} {int(r['clusters']):>5} {r['mae_base']:>9.4f} "
        f"{r['mde']:>8.4f} {r['mean']:>+9.4f} {r['ci_lo']:>+9.4f} {r['ci_hi']:>+9.4f} "
        f"{r['p_help']:>6.3f}")
say()
(HERE / "reports" / "07_contrasts.txt").write_text("\n".join(LINES), encoding="utf-8")
say(f"wrote {HERE / 'reports' / '07_contrasts.txt'}")
