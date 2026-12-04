"""Generate one Jupyter notebook per endpoint, covering EVERY model built for
that endpoint, with explanations.

Read-only over results/. Writes only claude_overnight/notebooks/.

Each notebook covers, where the files exist:
  1. the endpoint, its units, its split and its three tiers
  2. applicability-domain coverage of the 7 DFT features on this test set
  3. classical tiers A/B/C                     (*_results.csv, *_summary.json)
  4. the OPERA-method rebuild and published figure  (*_opera_rebuild.csv)
  5. the classical DFT ablation                (*_ablation.csv)
  6. every GNN arm                             (*_gnn.csv, GNN_ALL.csv)
  7. the transfer / pretraining arms           (*_gnn_pre*.csv)
  8. the four probe routes   (*_noise.csv, *_nodebde.csv, *_curve.csv, *_perfeat.csv)
  9. my independent open-source tier           (*_claude.csv)
 10. head-to-head, best per model class
 11. residual analysis from the saved predictions (*_preds.npz)
 12. a written verdict for the endpoint

Build:    python build_notebooks.py
Execute:  python build_notebooks.py --execute
"""
import os, sys, glob, json
import nbformat as nbf

ROOT = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
RES = os.path.join(ROOT, "results")
MINE = os.path.join(ROOT, "claude_overnight", "results")
OUT = os.path.join(ROOT, "claude_overnight", "notebooks")
os.makedirs(OUT, exist_ok=True)

# --------------------------------------------------------------- endpoint notes
# Hand-written context per endpoint. Only facts already established in
# ROUND25_FINAL_REPORT.md / the progress log go here; nothing is invented.
N = {
 "boiling_point": dict(
   unit="degC", pub="OPERA 22.08 RMSE",
   what="Normal boiling point. The largest test set with a usable fluorinated "
        "cell (115) and the endpoint the campaign probed most heavily.",
   note="The sharpest negative result in the project: all 7 DFT features "
        "degrade the fluorinated tier by 8-17%, while the same features "
        "*improve* a Morgan+RF model on the same tier by 23%. Plain `gnn` is "
        "the best arm here and every transfer arm is far worse."),
 "melting_point": dict(
   unit="degC", pub="OPERA 52.27 RMSE",
   what="Melting point. Hardest physchem endpoint (plain gnn r2 ~0.84 vs "
        "boiling point's 0.97), which is why the learning curve was run here too.",
   note="Confirms the boiling-point finding on a much weaker endpoint, so it "
        "is not an artefact of BP being easy. Gains only ~24% RMSE from a 10x "
        "training-set increase, against BP's 40% - most likely approaching a "
        "label-noise ceiling rather than a capacity ceiling."),
 "vapour_pressure": dict(
   unit="log10 units", pub="OPERA 1.0 RMSE",
   what="Vapour pressure. The campaign's one genuine exception.",
   note="THE OUTLIER OF THE WHOLE PROJECT. (1) My independent descriptor tier "
        "beats the GNN by 11.7% fluorinated and 12.5% on the all tier. "
        "(2) Four of the seven DFT features individually IMPROVE the GNN on "
        "the all tier (reduction -5.2%, logKow -4.9%). (3) It was the biggest "
        "DFT win in the classical ablation too (-26% fluorinated). Three "
        "independent routes agree that this endpoint behaves differently, and "
        "it is the one place the DFT features retain value against a graph."),
 "water_solubility": dict(
   unit="log10 mol/L", pub="OPERA 0.86 RMSE",
   what="Water solubility. Note: ZERO PFAS in the test split, so it speaks to "
        "general and fluorinated chemistry only.",
   note="Reduction potential is the one feature that helps here (-4.0% "
        "fluorinated), consistent with it being the only repeatedly useful "
        "column anywhere in the campaign."),
 "fraction_unbound": dict(
   unit="fraction", pub="no published metric",
   what="Fraction unbound in plasma. Largest fluorinated cell of any endpoint (151).",
   note="One of the clearest transfer wins: gnn+bde+pre(bde) at -7.8% "
        "fluorinated. The PFAS cell is n=3 and swings +-50%; ignore it."),
 "hlm_clearance": dict(
   unit="log10 clearance", pub="no published metric",
   what="Human liver microsomal clearance.",
   note="Pretraining on patents gives -6.9% fluorinated. Feature-BDE does nothing."),
 "rlm_clearance": dict(
   unit="log10 clearance", pub="no published metric",
   what="Rat liver microsomal clearance.",
   note="One of only two endpoints where gnn+bde as an INPUT FEATURE is the "
        "best arm (-5.4% fluorinated, just above the ~3% noise floor)."),
 "ppb_human": dict(
   unit="fraction bound", pub="no published metric",
   what="Plasma protein binding, human.",
   note="The other endpoint where feature-BDE wins outright (-5.7% fluorinated)."),
 "ppb_rat": dict(
   unit="fraction bound", pub="no published metric",
   what="Plasma protein binding, rat. Smallest fluorinated cell (48-49).",
   note="My tier and the GNN tie within the noise floor (+2.1%). Largest "
        "pretraining gain of any PK endpoint: gnn+bde+pre(bde) -13.9%."),
 "mdr1_efflux": dict(
   unit="log10 efflux ratio", pub="no published metric",
   what="MDR1 / P-gp efflux ratio.",
   note="gnn+bde+pre(patents) -8.8% fluorinated."),
 "solubility_ph68": dict(
   unit="log10 mol/L", pub="no published metric",
   what="Kinetic solubility at pH 6.8.",
   note="THE BIGGEST TRANSFER WIN IN THE CAMPAIGN: gnn+pre(patents) -21.4% "
        "fluorinated, with gnn+pre(bde) essentially tied at -20.9%. Strong "
        "evidence that BDE works as a pretraining objective even though it "
        "does nothing as an input feature."),
 "radiative_efficiency": dict(
   unit="W m-2 ppb-1", pub="published 0.05 RMSE (not reproduced)",
   what="Radiative efficiency - infrared absorption strength. Split is "
        "LEAVE-FAMILY-OUT, not random, so this is an extrapolation test.",
   note="An early lead here was RETRACTED. The 01:46 progress entry saw "
        "gnn+bde beating gnn by 1.7%; the arm matrix gave the same comparison "
        "the opposite sign (+2.3%). That contradiction is what established the "
        "~3% noise floor used throughout the report. Perfeat later came out "
        "clearly negative (every feature hurts, oxidation +12.4%). Also note "
        "the non-fluorinated tier has r2 of -1.6 to -2.3 - the model has "
        "essentially no skill there under leave-family-out."),
 "thyroid_in_vitro": dict(
   unit="activity", pub="published R2 0.81 (ours 0.386)",
   what="Thyroid in-vitro activity. TINY: train=29, test=10, and 100% "
        "fluorinated, so the fluorinated tier equals the all tier.",
   note="Too small to carry any weight. Reported for completeness only, and "
        "excluded from my own tier because train=29 is below any sane "
        "threshold. Its split is OURS: random 75/25 seed 0, not a shipped split."),
 "atmospheric_oh_rate": dict(
   unit="log10 rate", pub="Vreact, Zenodo (NOT RUN)",
   what="Atmospheric OH-radical reaction rate. NEVER RUN in any round.",
   note="Recommendation 1 of the final report. This is the highest-value "
        "single action available: it is the only published model shipping "
        "split, weights and environment together, AND OH abstraction is "
        "directly a function of C-H / C-F bond strength, making it the only "
        "endpoint where the BDE features have a first-principles mechanistic "
        "case rather than a correlational one. Blocked on authorising the "
        "1.8 MB CC BY 4.0 Zenodo download."),
}


def endpoints():
    eps = set()
    for pat in ("*_gnn.csv", "*_results.csv", "*_perfeat.csv"):
        for p in glob.glob(os.path.join(RES, pat)):
            b = os.path.basename(p)
            for suf in ("_gnn.csv", "_results.csv", "_perfeat.csv"):
                if b.endswith(suf):
                    eps.add(b[: -len(suf)])
    eps |= {os.path.basename(p).replace("_claude.csv", "")
            for p in glob.glob(os.path.join(MINE, "*_claude.csv"))}
    eps.discard("GNN")
    eps.discard("ABLATION")
    return sorted(e for e in eps if e in N or True)


SETUP = '''
%matplotlib inline
import os, sys, glob, json, warnings   # sys: section 12 and 13 extend sys.path
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
plt.rcParams["figure.dpi"] = 110
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)

EP   = "{ep}"
ROOT = r"{root}"
RES  = os.path.join(ROOT, "results")
MINE = os.path.join(ROOT, "claude_overnight", "results")
TIERS = ["all", "fluorinated", "non-fluorinated", "run>=4 (PFAS)"]
PRIMARY = "fluorinated"   # the primary read: n=48-151. See the report.

def load(path, where=RES):
    """Read a CSV if it exists; otherwise say so and return None."""
    p = path if os.path.isabs(path) else os.path.join(where, path)
    if not os.path.exists(p):
        print(f"[absent] {{os.path.basename(p)}} - this route was not run for {{EP}}")
        return None
    return pd.read_csv(p)

def show(df, cols=None, sort=None):
    if df is None or not len(df):
        print("(nothing to show)"); return
    d = df[cols] if cols else df
    if sort: d = d.sort_values(sort)
    print(d.to_string(index=False))

def pct(new, base):
    return np.nan if (base in (0, None) or not np.isfinite(base)) else 100*(new-base)/base

def barplot(labels, values, title, ylabel, highlight=None, figsize=(10,3.4)):
    fig, ax = plt.subplots(figsize=figsize)
    colors = ["#c44" if (highlight is not None and l == highlight) else "#47a"
              for l in labels]
    ax.bar(range(len(values)), values, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=.3)
    lo, hi = min(values), max(values)
    ax.set_ylim(lo - .08*(hi-lo+1e-9), hi + .08*(hi-lo+1e-9))
    plt.tight_layout(); plt.show()

print(f"endpoint: {{EP}}")
'''

HELP_TIER = '''
### How to read the three tiers

Every table below is scored on the same test split, cut three ways:

| tier | what it is | typical n |
|---|---|---|
| `all` | the whole test set | 121 - 2174 |
| `fluorinated` | every compound containing F - **the primary read** | 48 - 151 |
| `non-fluorinated` | the remainder, for contrast | - |
| `run>=4 (PFAS)` | perfluoro run of 4+ carbons | **3 - 15** |

The objective is a replacement platform for **fluorinated** chemistry, so the
`fluorinated` tier is the primary read. The PFAS cells are n=3-15: this project
has repeatedly watched them swing +-50% between arms on identical compounds, so
they are recorded as a footnote and **never** quoted as evidence.

**Noise floor: treat any per-endpoint difference under ~3% on the fluorinated
tier as not interpretable.** That figure is not a guess - it comes from finding
the same comparison (radiative efficiency, gnn vs gnn+bde) with opposite signs
in two different runs. These CSVs carry no seed-variance column, which is
recommendation 6 of the report.
'''


def md(t):
    return nbf.v4.new_markdown_cell(t.strip("\n"))


def code(t):
    return nbf.v4.new_code_cell(t.strip("\n"))


def build(ep):
    info = N.get(ep, dict(unit="?", pub="unknown", what="", note=""))
    cells = []

    cells.append(md(f"""
# {ep} — every model built for this endpoint

**Units:** {info['unit']}  ·  **Published reference:** {info['pub']}

{info['what']}

> **{info['note']}**

This notebook is generated by `claude_overnight/build_notebooks.py` from the
result files in `results/` and `claude_overnight/results/`. It re-reads those
files rather than re-fitting anything, so the numbers here are exactly the
numbers in `ROUND25_FINAL_REPORT.md`. Regenerate with
`python build_notebooks.py --execute`.

**The question the whole campaign asks:** do Nate's ML-predicted DFT features
(7 scalars) and ML-predicted bond dissociation energies (per-bond BDE) improve
property prediction for fluorinated chemistry — and if so, how should they be
supplied to the model?
"""))

    cells.append(code(SETUP.format(ep=ep, root=ROOT)))
    cells.append(md(HELP_TIER))

    # ---------------------------------------------------------------- 1. split
    cells.append(md("""
## 1. The test set and its tiers

`split_origin` matters: `shipped` means we are scoring on the published split
and the published figure is a like-for-like comparison. Anything else means the
split is ours and no published number is comparable.
"""))
    cells.append(code("""
g = load("GNN_ALL.csv")
if g is not None:
    gg = g[g.endpoint == EP]
    if len(gg):
        t = gg[gg.model == "gnn"][["subset", "n", "split_origin", "r2", "rmse"]]
        show(t)
        print("\\nsplit origin:", gg.split_origin.iloc[0])
        print("arms available for this endpoint:", gg.model.nunique())
    else:
        print(f"{EP} is not in GNN_ALL.csv")
"""))

    # ------------------------------------------------- 2. applicability domain
    cells.append(md("""
## 2. Applicability domain of the DFT features on this test set

**This is the single most under-reported number in the project.** Each of the 7
DFT scalars is itself an ML prediction from a surrogate model. `AD.txt` records
what share of *this* endpoint's test compounds fall inside each surrogate's own
training domain.

Where that share is a few percent, the feature column being handed to the GNN
is almost entirely **extrapolation** — not a measured quantity, and not even a
well-supported prediction. That is a mechanistic explanation for why these
features are not merely redundant but actively harmful, and it is the reason to
expect the harm to be *worst* on the tiers that are furthest from drug-like
chemistry.
"""))
    cells.append(code("""
ad_path = os.path.join(RES, "AD.txt")
if not os.path.exists(ad_path):
    print("[absent] AD.txt")
else:
    rows = [l.rstrip("\\n") for l in open(ad_path, encoding="utf-8", errors="replace")]
    hdr = [l for l in rows if l.strip().startswith("endpoint")]
    mine_rows = [l for l in rows if l.strip().startswith(EP)]
    if hdr and mine_rows:
        print(hdr[0])
        for l in mine_rows: print(l)
        vals = mine_rows[0].split()
        feats = hdr[0].split()[2:]
        nums = [float(x) for x in vals[2:]]
        barplot(feats, nums, f"{EP}: % of test compounds inside each DFT surrogate's training domain",
                "% in domain")
        print(f"\\nlowest coverage: {feats[int(np.argmin(nums))]} at {min(nums)}%")
        print(f"highest coverage: {feats[int(np.argmax(nums))]} at {max(nums)}%")
    else:
        print(f"no AD row for {EP}")
"""))

    # ------------------------------------------------------- 3. classical tiers
    cells.append(md("""
## 3. The classical model tiers (A / B / C)

Nate's pre-GNN pipeline. Tier A is fingerprint/descriptor baselines, tier B adds
the DFT block, tier C is the wide feature set with DFT. `*_results.csv` holds
every model fitted for this endpoint.

**Why this matters for interpreting everything below:** tier C beats tier A on
the fluorinated tier for 12 of 14 endpoints, so the classical baseline that the
GNN is later compared against is a strong one, not a straw man.
"""))
    cells.append(code("""
r = load(f"{EP}_results.csv")
if r is not None:
    for tier in ["all", PRIMARY, "run>=4 (PFAS)"]:
        d = r[r.subset == tier].sort_values("rmse")
        if not len(d): continue
        print(f"\\n--- {tier} (n={int(d.n.iloc[0])}) ---")
        show(d[["model", "rmse", "r2", "mae"]])
    d = r[r.subset == PRIMARY].sort_values("rmse")
    if len(d):
        barplot(list(d.model), list(d.rmse),
                f"{EP}: classical models, {PRIMARY} tier", "RMSE",
                highlight=d.model.iloc[0], figsize=(11, 3.6))

s = os.path.join(RES, f"{EP}_summary.json")
if os.path.exists(s):
    print("\\nbest classical per tier:")
    print(json.dumps(json.load(open(s)), indent=1))
"""))

    # ------------------------------------------------- 4. OPERA + published
    cells.append(md("""
## 4. The OPERA-method rebuild and the published figure

`*_opera_rebuild.csv` is OPERA's own method (PaDEL descriptors + genetic-algorithm
selection + weighted kNN) rebuilt on our split, and `*_opera_dft.csv` is that
same method with the DFT features offered to the GA. This is the fairest test of
"do the features help *inside the published model's own architecture*".
"""))
    cells.append(code("""
for f, label in [(f"{EP}_opera_rebuild.csv", "OPERA method rebuilt"),
                 (f"{EP}_opera_dft.csv", "OPERA method + DFT features offered to the GA")]:
    d = load(f)
    if d is not None:
        print(f"\\n--- {label} ---")
        # schema differs between the two files: the rebuild has model/r2,
        # the DFT variant has test/config and rmse only.
        keep = [c for c in ["model","test","config","subset","n","rmse","r2","mae"]
                if c in d.columns]
        sub = d[d.subset.isin(["all", PRIMARY, "run>=4 (PFAS)"])] if "subset" in d.columns else d
        show(sub[keep])
        if "config" in d.columns and "subset" in d.columns:
            f_rows = d[d.subset == PRIMARY].sort_values("rmse")
            if len(f_rows):
                print(f"\\n  best DFT config on {PRIMARY}: {f_rows.config.iloc[0]} "
                      f"at {f_rows.rmse.iloc[0]:.4f}")
                print(f"  worst: {f_rows.config.iloc[-1]} at {f_rows.rmse.iloc[-1]:.4f}")

rep = load("REPRODUCTION.csv")
if rep is not None:
    row = rep[rep.endpoint == EP]
    if len(row):
        print("\\n--- published reference ---")
        show(row)
"""))

    # ------------------------------------------- 5. classical DFT ablation
    cells.append(md("""
## 5. The DFT features inside a classical model

`*_ablation.csv`: each DFT feature added **alone** to the tier-A fingerprint
baseline, plus the whole block. `pct` is the change in RMSE, so **negative =
the feature helped**.

Keep this table in mind when you reach section 8 — on several endpoints the
features help here and hurt the GNN, and that contrast is the campaign's
central finding.
"""))
    cells.append(code("""
a = load(f"{EP}_ablation.csv")
if a is not None:
    for tier in ["all", PRIMARY]:
        d = a[a.subset == tier]
        if not len(d): continue
        print(f"\\n--- {tier} ---")
        show(d[["feature","n","baseline","with_feature","delta","pct"]].sort_values("pct"))
    d = a[a.subset == PRIMARY].sort_values("pct")
    if len(d):
        barplot([f.replace(" ALONE","") for f in d.feature], list(d.pct),
                f"{EP}: DFT features in a CLASSICAL model, {PRIMARY} tier (negative = helps)",
                "% change in RMSE", figsize=(10,3.4))
        best = d.iloc[0]
        print(f"\\nbest single feature here: {best.feature} at {best.pct:+.1f}%")
"""))

    # ------------------------------------------------------- 6. the GNN arms
    cells.append(md("""
## 6. Every GNN arm

The arm matrix. `gnn` is the plain message-passing graph network; the rest add
information on top:

| arm | what it adds |
|---|---|
| `gnn` | nothing — the graph alone |
| `gnn+dft` | the 7 DFT scalars concatenated at readout |
| `gnn+bdescalars` | aggregated BDE statistics (min/mean/max) at readout |
| `gnn+bde` | **per-bond** BDE as an edge feature — the headline hypothesis |
| `gnn+bde+dft` | both |

The question this answers: does handing the model a BDE number per bond beat
letting it infer bond strength from the graph itself?
"""))
    cells.append(code("""
g = load("GNN_ALL.csv")
if g is not None:
    gg = g[(g.endpoint == EP) & (~g.model.str.contains("pre", na=False))]
    for tier in ["all", PRIMARY, "run>=4 (PFAS)"]:
        d = gg[gg.subset == tier].sort_values("rmse")
        if not len(d): continue
        base = d[d.model == "gnn"].rmse
        base = float(base.iloc[0]) if len(base) else np.nan
        d = d.assign(vs_gnn_pct=[round(pct(v, base), 1) for v in d.rmse])
        print(f"\\n--- {tier} (n={int(d.n.iloc[0])}) ---")
        show(d[["model","rmse","r2","mae","vs_gnn_pct"]])
    d = gg[gg.subset == PRIMARY].sort_values("rmse")
    if len(d):
        barplot(list(d.model), list(d.rmse), f"{EP}: GNN arms, {PRIMARY} tier",
                "RMSE", highlight=d.model.iloc[0])
        print(f"\\nbest arm on {PRIMARY}: {d.model.iloc[0]} at {d.rmse.iloc[0]:.4f}")
        print("plain gnn is the best arm" if d.model.iloc[0] == "gnn"
              else f"plain gnn: {float(d[d.model=='gnn'].rmse.iloc[0]):.4f}")
"""))

    # -------------------------------------------------- 7. the transfer arms
    cells.append(md("""
## 7. The transfer / pretraining arms — where the fluorinated gains actually are

`pre(X)` means the encoder was re-initialised from a checkpoint pretrained on X
(`bde`, `patents`, or `patents_bde`) and then fine-tuned on this endpoint.
`,frozen` means the encoder was held fixed during fine-tuning.

**This is the campaign's positive finding.** The same BDE information that does
nothing as an input feature is worth 8–21% on the fluorinated tier when used as
a *pretraining objective* on the PK/ADME and solubility endpoints. Pretraining
shapes how the encoder represents bonding; handing BDE in as a number asks the
model to use a value it can already infer from the graph.

Two established constraints to check against this endpoint:
- **`,frozen` is almost always worse** than its unfrozen twin — the gain needs
  fine-tuning, not just feature reuse.
- **Transfer hurts boiling point, melting point and radiative efficiency**,
  where plain `gnn` wins outright. It is not blanket-applicable.
"""))
    cells.append(code("""
g = load("GNN_ALL.csv")
if g is not None:
    gg = g[g.endpoint == EP]
    d = gg[gg.subset == PRIMARY].sort_values("rmse")
    if len(d):
        base = d[d.model == "gnn"].rmse
        base = float(base.iloc[0]) if len(base) else np.nan
        d = d.assign(vs_gnn_pct=[round(pct(v, base), 1) for v in d.rmse])
        print(f"--- ALL {len(d)} arms, {PRIMARY} tier (n={int(d.n.iloc[0])}) ---")
        show(d[["model","rmse","r2","vs_gnn_pct"]])
        barplot(list(d.model), list(d.rmse),
                f"{EP}: all arms incl. transfer, {PRIMARY} tier", "RMSE",
                highlight=d.model.iloc[0], figsize=(12,4))

        print("\\n--- frozen vs unfrozen ---")
        for m in sorted(x for x in d.model if ",frozen" in x):
            tw = m.replace(",frozen", "")
            a = float(d[d.model == m].rmse.iloc[0])
            b = d[d.model == tw].rmse
            if len(b):
                b = float(b.iloc[0])
                verdict = "frozen WORSE" if a > b else "frozen better"
                print(f"  {tw:34s} unfrozen {b:9.4f}   frozen {a:9.4f}   {verdict} ({pct(a,b):+.1f}%)")
"""))

    # --------------------------------------------------- 8. the probe routes
    cells.append(md("""
## 8. The four probe routes

These were the round-25 campaign proper: 22 jobs designed to answer four
specific questions about the BDE and DFT features. Each ran with 3 seeds.
"""))

    cells.append(md("""
### 8a. Noise sweep — is the BDE model's *accuracy* the limiting factor?

BDE edge values are corrupted with gaussian noise at 0 / 1 / 2 / 5 / 10
kcal/mol. The BDE model's own error is about **1 kcal/mol**, so noise=10 is ten
times its real error.

- **Flat from 0 to 5** → accuracy is not the limiting factor. More BDE training
  data would not change the downstream result.
- **Degrades steeply** → accuracy IS limiting and more BDE training data helps.

This was Nate's key question. Answer across the campaign: **flat on 6/6
endpoints that have a scoreable cell.** A feature whose numerical values can be
replaced with noise without hurting is a feature contributing nothing but
variance.
"""))
    cells.append(code("""
d = load(f"{EP}_noise.csv")
if d is not None:
    print("columns:", list(d.columns))
    show(d)
    lvlcol = next((c for c in d.columns if "noise" in c.lower() or "sigma" in c.lower()), None)
    if lvlcol:
        fig, ax = plt.subplots(figsize=(7,3.6))
        for tier in ["all", PRIMARY, "run>=4 (PFAS)"]:
            t = d[d.subset == tier].sort_values(lvlcol)
            if len(t) > 1:
                ax.plot(t[lvlcol], t.rmse, marker="o",
                        label=f"{tier} (n={int(t.n.iloc[0])})")
        ax.axvline(1, ls=":", c="k", lw=1)
        ax.annotate("BDE model's real error", xy=(1, ax.get_ylim()[1]),
                    fontsize=7, rotation=90, va="top", ha="right")
        ax.set_xlabel("gaussian noise added to BDE edges (kcal/mol)")
        ax.set_ylabel("RMSE"); ax.legend(fontsize=7)
        ax.set_title(f"{EP}: does corrupting the BDE values hurt?", fontsize=10)
        ax.grid(alpha=.3); plt.tight_layout(); plt.show()
        for tier in ["all", PRIMARY]:
            t = d[d.subset == tier].sort_values(lvlcol)
            if len(t) > 1:
                a, b = float(t.rmse.iloc[0]), float(t.rmse.iloc[-1])
                print(f"  {tier:16s} noise 0 -> max: {a:.4f} -> {b:.4f}  ({pct(b,a):+.1f}%)")
"""))

    cells.append(md("""
### 8b. Node-level BDE — does a *per-atom* encoding help where per-bond did not?

Compares `gnn` / `gnn+bde` / `gnn+bdenode` / `gnn+bde+bdenode`. If per-bond BDE
failed because of how it was *attached* to the graph rather than because the
information is redundant, a per-atom encoding should rescue it.

Campaign answer: **no — `bdenode` is worse than plain `gnn` on 7/7 endpoints**,
and adding it on top of `bde` does not help either. Consistent with extra input
dimensions carrying no usable signal.
"""))
    cells.append(code("""
d = load(f"{EP}_nodebde.csv")
if d is not None:
    for tier in ["all", PRIMARY]:
        t = d[d.subset == tier].sort_values("rmse")
        if not len(t): continue
        base = t[t.model == "gnn"].rmse
        base = float(base.iloc[0]) if len(base) else np.nan
        t = t.assign(vs_gnn_pct=[round(pct(v, base), 1) for v in t.rmse])
        print(f"\\n--- {tier} (n={int(t.n.iloc[0])}) ---")
        show(t[["model","rmse","r2","vs_gnn_pct"]])
    t = d[d.subset == PRIMARY].sort_values("rmse")
    if len(t):
        barplot(list(t.model), list(t.rmse),
                f"{EP}: per-bond vs per-atom BDE, {PRIMARY} tier", "RMSE",
                highlight=t.model.iloc[0], figsize=(8,3.4))
"""))

    cells.append(md("""
### 8c. Learning curve — do the features substitute for endpoint data?

Trains on 10% / 25% / 50% / 100% of the endpoint's training set, with and
without the BDE edge feature.

- **Advantage shrinks as data grows** → the feature is substituting for data.
- **Advantage stays constant** → it carries orthogonal information.

Campaign answer on both endpoints where this ran: **neither — there is no
advantage at any training fraction to trade away.** The gnn/gnn+bde gap
alternates sign and stays inside ±3.5%, smaller than the spread between
adjacent fractions. Endpoint data is what moves these endpoints.
"""))
    cells.append(code("""
d = load(f"{EP}_curve.csv")
if d is not None:
    fcol = next((c for c in d.columns if "frac" in c.lower()), None)
    show(d)
    if fcol:
        fig, ax = plt.subplots(figsize=(7,3.6))
        for tier in ["all", PRIMARY]:
            for mdl, ls in [("gnn", "-"), ("gnn+bde", "--")]:
                t = d[(d.subset == tier) & (d.model == mdl)].sort_values(fcol)
                if len(t) > 1:
                    ax.plot(t[fcol], t.rmse, marker="o", ls=ls, label=f"{mdl} / {tier}")
        ax.set_xlabel("fraction of endpoint training data"); ax.set_ylabel("RMSE")
        ax.set_title(f"{EP}: learning curve, gnn vs gnn+bde", fontsize=10)
        ax.legend(fontsize=7); ax.grid(alpha=.3); plt.tight_layout(); plt.show()
        for tier in ["all", PRIMARY]:
            print(f"\\n  {tier}:")
            for fr in sorted(d[fcol].unique()):
                t = d[(d.subset == tier) & (d[fcol] == fr)]
                a = t[t.model == "gnn"].rmse; b = t[t.model == "gnn+bde"].rmse
                if len(a) and len(b):
                    print(f"    frac {fr}: gnn {float(a.iloc[0]):9.4f}  "
                          f"gnn+bde {float(b.iloc[0]):9.4f}  ({pct(float(b.iloc[0]), float(a.iloc[0])):+.1f}%)")
"""))

    cells.append(md("""
### 8d. Per-feature ablation — each DFT scalar alone at GNN readout

The cleanest test of the DFT block: each of the 7 features on its own, against
plain `gnn`. **Positive % = worse.**

Campaign answer: every feature's median is positive on the fluorinated tier
(oxidation +1.8 through logKow +8.6). Allowing post-hoc selection of the best of
seven per endpoint — which should beat baseline by chance alone — wins on 5/7
endpoints with a median gain of just **−0.3%**. Seven shots and the freedom to
pick the winner afterwards buys nothing.

Compare this directly with section 5: on several endpoints the same features
help a fingerprint model and hurt the graph model. **The information is real,
but it is already in the graph.**
"""))
    cells.append(code("""
d = load(f"{EP}_perfeat.csv")
if d is not None:
    for tier in ["all", PRIMARY]:
        t = d[d.subset == tier].sort_values("rmse")
        if not len(t): continue
        base = t[t.model == "gnn"].rmse
        base = float(base.iloc[0]) if len(base) else np.nan
        t = t.assign(vs_gnn_pct=[round(pct(v, base), 1) for v in t.rmse])
        print(f"\\n--- {tier} (n={int(t.n.iloc[0])}) ---")
        show(t[["model","rmse","r2","vs_gnn_pct"]])
    t = d[d.subset == PRIMARY]
    base = t[t.model == "gnn"].rmse
    if len(t) and len(base):
        base = float(base.iloc[0])
        t2 = t[t.model != "gnn"].assign(p=[pct(v, base) for v in t[t.model != "gnn"].rmse]).sort_values("p")
        barplot([m.replace("gnn+","") for m in t2.model], list(t2.p),
                f"{EP}: each DFT feature alone at GNN readout, {PRIMARY} tier (positive = worse)",
                "% change vs plain gnn", figsize=(10,3.4))
        helped = t2[t2.p < 0]
        print(f"\\nfeatures that beat plain gnn on {PRIMARY}: "
              f"{len(helped)}/{len(t2)}" + (f" -> {', '.join(helped.model)}" if len(helped) else ""))
        print(f"best possible post-hoc pick: {t2.p.min():+.1f}%   "
              f"(noise floor is ~3%, so treat anything inside that as nothing)")
"""))

    # ------------------------------------------------ 9. my open-source tier
    cells.append(md("""
## 9. The independent open-source tier

Built to answer a question the campaign could not answer about itself: **is the
GNN good, or is the comparison baseline weak?** Every other tier here shares
lineage with Nate's pipeline. This one shares none.

- RDKit descriptors (~210) + 14 fluorine-aware engineered features (nF, F/heavy,
  F/C, nCF3, nCF2, nCF, nSO3H, nCOOH, ether count, longest perfluoro run,
  run≥4 / run≥6 flags, unaccounted F) + MACCS 167 + Morgan r2 2048 + Morgan r3
  1024, cleaned to 1,838–3,455 columns.
- Six learners — RidgeCV, RandomForest, ExtraTrees, HistGradientBoosting,
  XGBoost, SVR (n≤3000) — blended by non-negative least squares on out-of-fold
  predictions, with **grouped** folds where the test split is leave-family-out.
- **None of the DFT features are used.** CPU only.
- Splits replicate `gnn_run.py` exactly and scoring uses `lib.evaluate.three_tier`,
  so these numbers sit directly beside the GNN numbers.

Two bugs were found and fixed in this tier; both are documented in the report.
All numbers below are post-fix. **Caveat: fixed hyperparameters scaled to
dataset size, no search, one seed — this is a strong classical ceiling, not an
exhaustively tuned one.**
"""))
    cells.append(code("""
c = load(f"{EP}_claude.csv", MINE)
if c is not None:
    c = c.assign(model=c.model.str.replace("claude_", "", regex=False))
    for tier in ["all", PRIMARY, "run>=4 (PFAS)"]:
        t = c[c.subset == tier].sort_values("rmse")
        if not len(t): continue
        print(f"\\n--- {tier} (n={int(t.n.iloc[0])}) ---")
        show(t[["model","rmse","r2","mae"]])
    t = c[c.subset == PRIMARY].sort_values("rmse")
    if len(t):
        barplot(list(t.model), list(t.rmse),
                f"{EP}: my six learners + NNLS blend, {PRIMARY} tier", "RMSE",
                highlight=t.model.iloc[0], figsize=(8,3.4))
    try:
        w = json.loads(c.blend_weights.iloc[0])
        print("\\nblend weights (fitted on out-of-fold predictions):")
        for k, v in sorted(w.items(), key=lambda kv: -kv[1]):
            print(f"  {k:7s} {v:.4f}" + ("   <- dropped" if v == 0 else ""))
        print(f"\\nfit time: {c.secs.iloc[0]:.0f} s   unit: {c.unit.iloc[0]}")
    except Exception as e:
        print("(no blend weights)", e)
"""))

    # --------------------------------------------------- 10. head-to-head
    cells.append(md("""
## 10. Head-to-head — best of each model class

The bottom line for this endpoint. Negative percentage means the GNN beats my
independent tier.

Campaign-wide, on the fluorinated tier: **the GNN's best arm wins 11 of 13,
median −7.3%.** But *plain* `gnn` wins only 6 of 13 (median +0.6%), so roughly
half the GNN's advantage over a strong independent baseline comes from the
transfer arms rather than the architecture alone.
"""))
    cells.append(code("""
P = load(os.path.join(ROOT, "claude_overnight", "PLATFORM_COMPARISON.csv"))
if P is not None:
    t = P[P.endpoint == EP]
    if len(t):
        for tier in [PRIMARY, "all", "run>=4 (PFAS)"]:
            tt = t[t.tier == tier]
            if len(tt):
                print(f"\\n--- {tier} ---")
                show(tt.drop(columns=["endpoint","tier"]))
        tt = t[t.tier == PRIMARY]
        if len(tt):
            row = tt.iloc[0]
            labels, vals = [], []
            for col, lab in [("mine_best","my best"), ("gnn_plain","plain gnn"),
                             ("gnn_best","best GNN arm"), ("classical_C","classical tier C")]:
                if col in tt.columns and np.isfinite(row.get(col, np.nan)):
                    labels.append(lab); vals.append(float(row[col]))
            if vals:
                barplot(labels, vals, f"{EP}: best of each class, {PRIMARY} tier (n={int(row.n)})",
                        "RMSE", highlight=labels[int(np.argmin(vals))], figsize=(7,3.4))
                print(f"\\nWINNER on {PRIMARY}: {labels[int(np.argmin(vals))]} at {min(vals):.4f}")
"""))

    # ------------------------------------- 11. residuals from saved preds
    cells.append(md("""
## 11. Residual analysis from the saved predictions

`*_preds.npz` holds the actual per-compound predictions and SMILES, so this
section goes beyond summary statistics: where does each model fail, and are the
failures the same compounds?

This is the part of the analysis the summary CSVs cannot show, and it is where
to look before trusting any of the small-n cells above.
"""))
    cells.append(code("""
zp = os.path.join(RES, f"{EP}_gnn_preds.npz")
if not os.path.exists(zp):
    print(f"[absent] {EP}_gnn_preds.npz")
else:
    z = np.load(zp, allow_pickle=True)
    obs = z["obs"]; smi = z["smiles"]
    arms = [k for k in z.keys() if k not in ("obs", "smiles")]
    print("arms with saved predictions:", arms)
    nF = np.array([s.count("F") for s in smi])
    isF = nF > 0

    fig, axes = plt.subplots(1, min(3, len(arms)), figsize=(4.2*min(3,len(arms)), 4.0))
    axes = np.atleast_1d(axes)
    for ax, arm in zip(axes, arms[:3]):
        p = z[arm]
        ax.scatter(obs[~isF], p[~isF], s=7, alpha=.35, label="non-F", c="#888")
        ax.scatter(obs[isF], p[isF], s=16, alpha=.85, label="fluorinated", c="#c44")
        lo, hi = float(min(obs.min(), p.min())), float(max(obs.max(), p.max()))
        ax.plot([lo,hi],[lo,hi], "k--", lw=1)
        rm = float(np.sqrt(np.mean((p-obs)**2)))
        rmF = float(np.sqrt(np.mean((p[isF]-obs[isF])**2))) if isF.sum() else np.nan
        ax.set_title(f"{arm}\\nall RMSE {rm:.3f} | F {rmF:.3f}", fontsize=9)
        ax.set_xlabel("observed"); ax.set_ylabel("predicted"); ax.legend(fontsize=7)
        ax.grid(alpha=.25)
    plt.tight_layout(); plt.show()

    print("\\n--- worst 10 compounds for plain gnn (fluorinated only) ---")
    base = z[arms[0]] if "gnn" not in arms else z["gnn"]
    err = np.abs(base - obs)
    idx = np.argsort(-np.where(isF, err, -1))[:10]
    w = pd.DataFrame(dict(smiles=[smi[i][:58] for i in idx],
                          nF=[int(nF[i]) for i in idx],
                          obs=[round(float(obs[i]),3) for i in idx],
                          pred=[round(float(base[i]),3) for i in idx],
                          abs_err=[round(float(err[i]),3) for i in idx]))
    show(w)

    print("\\n--- do the arms fail on the SAME compounds? (correlation of |error|) ---")
    E = pd.DataFrame({a: np.abs(z[a]-obs) for a in arms})
    print(E.corr().round(3).to_string())
    print("\\nHigh correlation => the arms share their failure modes, i.e. the extra")
    print("information is not fixing a distinct class of compound.")
"""))

    # ------------------------------------------- 12. the comparable baseline
    cells.append(md(f"""
## 12. The comparable baseline

Sections 1-11 answer *does this feature help*. This section answers a more basic
question: **what is this model's accuracy, stated so a future model can be
compared against it?**

Two things were wrong with the numbers above.

**No spread.** The arm matrix trained 3-5 seeds per arm, averaged their
predictions into one ensemble, and scored that once. The seeds bought accuracy
but left no standard deviation, so a 3% gap between two arms could not be told
apart from run-to-run noise - and most of the DFT deltas are around 3%.

**Two different test sets.** The GNN dropped train/test duplicate molecules
before predicting; the classical and independent tiers did not. So when the
tiers were compared they were sometimes answering slightly different questions.

The baseline re-run fixes both. The model predicts **every** test row and the
duplicate filter is applied when scoring, so one fit yields two numbers:
`as_shipped` over the whole published test set, which is the only basis for
claiming we beat a published figure, and `leak_free` with duplicates removed,
which is what the model can actually do. Each seed is scored separately.

The duplicate census is in `baseline/LEAKAGE_CENSUS.csv`, with the frozen
per-molecule record in `baseline/TESTSET_MANIFEST.json`. No model picks its own
test set any more - they all read that file.
"""))
    cells.append(code(f"""
# The duplicate census for this endpoint. Eight of the fourteen endpoints have
# zero train/test overlap by any criterion, so for those the two tracks are
# identical - worth seeing rather than assuming.
BASE = os.path.join(ROOT, "baseline")
_c = os.path.join(BASE, "LEAKAGE_CENSUS.csv")
if os.path.exists(_c):
    _t = pd.read_csv(_c)
    _t = _t[_t.endpoint == "{ep}"]
    if len(_t):
        _r = _t.iloc[0]
        print(f"test records           {{_r.n_test}}")
        print(f"duplicated in training {{_r.leak_ikey_records}}  ({{_r.leak_ikey_pct}}%)")
        print(f"  by exact SMILES      {{_r.leak_exact_records}}")
        print(f"  by canonical SMILES  {{_r.leak_canon_records}}")
        print(f"  by InChIKey          {{_r.leak_ikey_records}}")
        print(f"clean test records     {{_r.clean_n}}  "
              f"(fluorinated {{_r.clean_fluorinated}}, run>=4 {{_r.clean_run4}})")
        print(f"published reference    R2={{_r.pub_r2}}  RMSE={{_r.pub_rmse}}")
    else:
        print("{ep} is not in the census")
else:
    print("run baseline/leakage_census.py first")
"""))
    cells.append(code(f"""
# Per-seed results, both tracks. Re-run from a shell with
#     python baseline/run_baseline.py {ep}
# to regenerate; this cell only reads what is already there.
_b = os.path.join(BASE, "results", "{ep}_baseline.csv")
if os.path.exists(_b):
    base_tbl = pd.read_csv(_b)
    print(f"{{base_tbl.model.nunique()}} arms, {{len(base_tbl)}} rows, "
          f"split = {{base_tbl.split_origin.iloc[0]}}")
else:
    base_tbl = None
    print("no baseline yet for {ep}")
base_tbl.head(8).round(4) if base_tbl is not None else "-"
"""))
    cells.append(code("""
# Mean and sd across seeds. The sd is the point: read it before believing any
# small difference between two arms.
if base_tbl is not None:
    sys.path.insert(0, os.path.join(ROOT, "lib"))
    import protocol as PROT
    _single = base_tbl[base_tbl["agg"] == "single"]
    _agg = PROT.aggregate([_single])
    for _tier in ("fluorinated", "all", "run>=4 (PFAS)"):
        _s = _agg[_agg.subset == _tier]
        if not len(_s):
            continue
        print(f"\\n--- {_tier}")
        print(_s[["model", "track", "n", "rmse_mean", "rmse_std",
                  "r2_mean", "r2_std", "reps"]].round(4).to_string(index=False))
    print("\\nA gap between two arms smaller than their sds is not a result.")
"""))
    cells.append(code("""
# Does removing duplicates change this endpoint's answer at all?
if base_tbl is not None:
    _e = base_tbl[base_tbl["agg"] == "ensemble"]
    _p = _e.pivot_table(index=["model", "subset"], columns="track", values="rmse")
    if {"as_shipped", "leak_free"}.issubset(_p.columns):
        _p["delta_pct"] = 100 * (_p.leak_free - _p.as_shipped) / _p.as_shipped
        print(_p.round(4).to_string())
        print("\\npositive delta = the model looks WORSE once duplicates are removed,")
        print("i.e. part of its apparent accuracy was recall. Zero means the")
        print("published test set is clean for this endpoint.")
"""))
    cells.append(code(f"""
# Per-compound predictions: every seed over the FULL test set, plus the leak
# flag, the applicability-domain similarity and the head-group family.
_npz = os.path.join(BASE, "results", "{ep}_baseline_preds.npz")
if os.path.exists(_npz):
    _z = np.load(_npz, allow_pickle=True)
    _d = pd.DataFrame(dict(smiles=_z["smiles"], obs=_z["obs"], leaked=_z["leaked"],
                           domain_sim=_z["domain_sim"], family=_z["family"]))
    print(f"{{len(_d)}} test molecules\\n")
    print("head-group families:")
    print(_d.family.value_counts().to_string())
    print("\\napplicability domain (mean ECFP4 Tanimoto to 5 nearest training molecules)")
    print(f"  median {{_d.domain_sim.median():.3f}}")
    print(f"  below 0.3, i.e. outside the evaluated domain: "
          f"{{int((_d.domain_sim < 0.3).sum())}} of {{len(_d)}}")
    print("\\nPublished PFAS guidance treats a mean top-5 similarity under roughly")
    print("0.3-0.4 as outside the domain a model was actually evaluated on.")
else:
    print("no per-compound predictions yet")
"""))
    cells.append(code(f"""
# The independent tier, refit on the same rows so the two families are
# comparable. Produced by baseline/run_tiers.py.
_tfile = os.path.join(BASE, "results", "{ep}_tiers.csv")
if os.path.exists(_tfile):
    tiers_tbl = pd.read_csv(_tfile)
    _f = tiers_tbl[tiers_tbl.subset == "fluorinated"]
    print(_f[["model", "track", "n", "r2", "rmse"]].round(4).to_string(index=False))
    print("\\nSingle fit at seed 0, so these are point estimates with no spread,")
    print("unlike the GNN rows above. Comparing the two is a soft comparison,")
    print("not a significance test.")
else:
    print("no tier refit yet for {ep}")
"""))

    # --------------------------------------------------- 14. campaign 26
    cells.append(md(f"""
## 13. Campaign 26 — the two hard splits, and spread on both families

Section 12 fixed the test set. This section fixes two things that were still
open after it.

**The splits that test the actual claim.** Sections 1-12 all score on the
*shipped* split, which is a random or semi-random cut of the dataset: a test
molecule usually has a close relative in training. Two harder splits were
implemented in `lib/protocol.py` and had never been fitted against. Campaign 26
fits them.

| split | what it asks | how the test set is drawn |
|---|---|---|
| `shipped` | how accurate is it on the published split | the authors' cut |
| `cluster_out` | can it predict a *structural neighbourhood* it has never seen | Butina clusters (Tanimoto, ECFP4 2048, cutoff 0.6) dealt to 5 folds; a whole fold is held out, and no cluster is ever split |
| `loso` | can it predict a *PFAS family* it has never seen | one head group (PFCA / PFSA / PFECA / FTOH / FTS / FOSA) held out entirely |

`loso` is the one that matters for a replacement-screening platform, because
that is literally the task: a new chemistry arrives and the model has never
seen anything like it.

**Spread on both families.** The baseline table gave the GNN rows a seed sd and
the classical rows a single fit at seed 0. Campaign 26 refits the classical tier
at six seeds — 42, 43, 44 to select on and 47, 48, 49 held back and never
selected on.

Two caveats that travel with every number below, and are not footnotes:

- **`claude_blend`'s sd is a lower bound.** Its NNLS weights are fitted once,
  from a seed-42 out-of-fold pass, and then held fixed while the base models are
  refitted per seed. So its spread covers the fits and not the weight selection.
  The per-model arms (`claude_ridge` … `claude_svr`) have complete spread.
  `claude_ridge` and `claude_svr` are deterministic, so an sd of exactly 0 for
  those two is correct, not a bug.
- **Read MAE/IQR, not R2, on `loso`.** A single chemical family has a much
  narrower property range than the whole dataset, so R2 — which is measured
  against the test set's own variance — can be strongly negative while the
  absolute error is unremarkable. The `obs_iqr` column shows how narrow each
  holdout is.
"""))
    cells.append(code(f"""
C26 = os.path.join(ROOT, "campaign26")
_all = os.path.join(C26, "CAMPAIGN26_ALL.csv")
if not os.path.exists(_all):
    c26 = None
    print("[absent] CAMPAIGN26_ALL.csv - run campaign26/queue26.ps1 then aggregate26.py")
else:
    c26 = pd.read_csv(_all)
    c26 = c26[c26.endpoint == "{ep}"]
    if not len(c26):
        print("campaign 26 has no units for {ep} yet")
    else:
        print("units run for {ep}:")
        for (m, p), d in c26.groupby(["split_mode", "split_param"]):
            print(f"  {{m:12s}} {{p:20s}} arms={{d.model.nunique():2d}} "
                  f"seeds={{sorted(d.seed.unique())}}  n_test={{int(d.n.max())}}")
        print()
        print(c26[["split_mode", "split_param", "split_desc"]]
              .drop_duplicates().to_string(index=False))
"""))
    cells.append(code("""
# Mean +- sd per arm, select seeds and held-back seeds side by side.
# A gap between two arms smaller than their sds is not a result.
if c26 is not None and len(c26):
    sys.path.insert(0, os.path.join(ROOT, "campaign26"))
    import lib26 as L26
    for (m, p), d in c26.groupby(["split_mode", "split_param"]):
        dd = d[(d.track == "leak_free") & (d.subset == PRIMARY)]
        if not len(dd):
            dd = d[(d.track == "leak_free") & (d.subset == "all")]
            lab = "all"
        else:
            lab = PRIMARY
        if not len(dd):
            continue
        a = L26.agg26(dd)
        print(f"\\n=== {m} / {p}   ({lab} tier, leak_free, n={int(dd.n.max())}, "
              f"obs IQR={dd.obs_iqr.dropna().median():.4g})")
        cols = ["model", "seed_group", "n", "rmse_mean", "rmse_std",
                "mae_mean", "mae_over_iqr_mean", "r2_mean", "seeds"]
        print(a[cols].sort_values(["seed_group", "rmse_mean"])
              .round(4).to_string(index=False))
"""))
    cells.append(code("""
# The campaign tables, filtered to this endpoint. `verdict` is "win" only when
# the gap clears BOTH the control's sd and the pooled sd; otherwise the two arms
# are inside each other's noise and the difference is not a result.
for fn, title in [("JOB2_MULTISEED_TABLE.csv", "shipped split, both families with spread"),
                  ("CLUSTEROUT_TABLE.csv", "Butina cluster-out"),
                  ("LOSO_TABLE.csv", "leave-one-subclass-out")]:
    p = os.path.join(ROOT, "campaign26", fn)
    if not os.path.exists(p):
        print(f"[absent] {fn}")
        continue
    t = pd.read_csv(p)
    t = t[t.endpoint == EP]
    if not len(t):
        print(f"\\n--- {title}: no row for {EP}")
        continue
    print(f"\\n--- {title}")
    keep = [c for c in t.columns if c not in ("endpoint", "tier", "track")]
    print(t[keep].T.to_string())
"""))
    cells.append(code("""
# Per-held-out-family detail. The average over families hides the failure mode:
# a model can look acceptable on average while being useless on one subclass.
p = os.path.join(ROOT, "campaign26", "LOSO_TABLE.csv")
if os.path.exists(p):
    t = pd.read_csv(p)
    if len(t):
        cols = [c for c in ["endpoint", "split", "n", "obs_iqr",
                            "classical_best", "classical_best_mae",
                            "classical_best_mae_iqr", "classical_best_r2",
                            "gnn_best", "gnn_best_mae", "gnn_best_mae_iqr",
                            "gnn_best_r2", "winner", "verdict"] if c in t.columns]
        print("ALL endpoints, per held-out family (MAE/IQR is the column to read):")
        print(t[cols].sort_values(["split", "endpoint"]).to_string(index=False))
        if "classical_best_mae_iqr" in t.columns:
            print("\\nMAE/IQR by held-out family, median over endpoints:")
            print(t.groupby("split")[["classical_best_mae_iqr"]]
                  .median().round(3).to_string())
"""))

    # ----------------------------------------------------- 14. the verdict
    cells.append(md(f"""
## 14. Verdict for {ep}

{info['note']}

### Campaign-wide conclusions this endpoint contributes to

1. **BDE accuracy is not the limiting factor.** The noise sweep is flat at ten
   times the BDE model's real error on 6/6 scoreable endpoints. More BDE
   training data will not move any downstream number — stop spending there.
2. **BDE and DFT as *input features* do not help a graph model.** Four
   independent routes agree (noise, nodebde, curve, perfeat), and the per-bond
   edge feature's median effect across 14 endpoints on the fluorinated tier is
   about zero (7 better, 7 worse).
3. **The information is real but redundant.** The same features cut a Morgan+RF
   model's boiling-point fluorinated error by 23% and *raise* the GNN's by
   8–17%. Once a model can read the graph, they become extra dimensions that
   cost accuracy — and the applicability-domain numbers in section 2 explain
   why the cost is as large as it is.
4. **BDE works as a pretraining objective.** 8–21% on the fluorinated tier for
   the PK/ADME and solubility endpoints, unfrozen only, and not on the physical
   endpoints. This is the campaign's positive finding and it has had exactly one
   configuration tested.
5. **Reduction potential is the one feature worth keeping under test** — the
   only column repeatedly non-harmful or helpful.
6. **Vapour pressure is the exception to all of the above** and deserves its own
   architecture investigation.
7. **No PFAS claim is supportable.** Every PFAS cell is n=3–15. Read all of this
   as fluorinated chemistry (n=48–151), which is what the data supports.

See `ROUND25_FINAL_REPORT.md` for the cross-endpoint tables and the eight
recommendations.
"""))
    return cells, info


def main():
    execute = "--execute" in sys.argv
    eps = endpoints()
    print(f"building {len(eps)} notebooks -> {OUT}\n")
    built = []
    for ep in eps:
        cells, _ = build(ep)
        nb = nbf.v4.new_notebook(cells=cells)
        nb.metadata = {"kernelspec": {"display_name": "Python 3",
                                      "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}
        p = os.path.join(OUT, f"{ep}.ipynb")
        nbf.write(nb, p)
        built.append(p)
        print(f"  wrote {ep}.ipynb  ({len(cells)} cells)")

    # endpoint with no result files at all still gets a notebook (documents the gap)
    if "atmospheric_oh_rate" not in eps:
        cells, _ = build("atmospheric_oh_rate")
        nb = nbf.v4.new_notebook(cells=cells)
        nb.metadata = {"kernelspec": {"display_name": "Python 3",
                                      "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}
        p = os.path.join(OUT, "atmospheric_oh_rate.ipynb")
        nbf.write(nb, p)
        built.append(p)
        print("  wrote atmospheric_oh_rate.ipynb (documents the untested endpoint)")

    if execute:
        from nbconvert.preprocessors import ExecutePreprocessor
        ok, bad = [], []
        for p in built:
            print(f"\nexecuting {os.path.basename(p)} ...", end=" ", flush=True)
            nb = nbf.read(p, as_version=4)
            try:
                ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(
                    nb, {"metadata": {"path": OUT}})
                nbf.write(nb, p)
                print("OK"); ok.append(p)
            except Exception as e:
                nbf.write(nb, p)
                print(f"FAILED: {type(e).__name__}: {str(e)[:300]}")
                bad.append((p, f"{type(e).__name__}: {str(e)[:300]}"))
        print(f"\n{len(ok)} executed cleanly, {len(bad)} failed")
        for p, e in bad:
            print(f"  {os.path.basename(p)}: {e}")


if __name__ == "__main__":
    main()
