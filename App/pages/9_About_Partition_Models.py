import streamlit as st

st.set_page_config(page_title="About - Partition Coefficients", layout="wide")
st.caption("Model version: v1.0")
st.title("About the Partition Coefficient Models")

# ── Overview ────────────────────────────────────────────────────────────────
st.markdown("""
## What these models predict

Two separate models, both trained on DFT-calculated partition coefficients from the
PFAS Quantum Chemistry Database:

- **logKow** -- octanol-water partition coefficient. Higher values mean more lipophilic.
- **logKaw** -- air-water partition coefficient. Lower values mean less volatile.

Both are **molecule-level** properties. Unlike dipole moment or HOMO-LUMO gap, a
partition coefficient is a property of the molecule across two phases, so it does not
change with the solvent environment selected elsewhere in this app. One SMILES in, one
pair of numbers out.

<br>

<strong>Model Version</strong><br>
v1.0 (Preliminary)<br>
<em>version still being benchmarked, updates expected mid October 2026</em>

<br>

<strong>Partial underlying Data and QM methodology</strong><br>
<a href="https://github.com/mmarciesky/PFAS_Database" target="_blank">
PFAS Quantum Chemistry Database
</a>
""", unsafe_allow_html=True)

st.divider()

# ── Where this model currently sits ──────────────────────────────────────────
st.markdown("## Where these models currently sit")

st.warning(
    "**The partition coefficient DFT is not yet benchmarked against experiment.** "
    "Every other property in this database has been. Until that benchmarking is done, "
    "the error figures below describe how faithfully the ML model reproduces the "
    "*calculation* -- they are not a statement about agreement with measured logKow or "
    "logKaw values."
)

st.markdown("""
In other words, these models are **surrogates for the DFT**. They exist so that a
partition coefficient can be estimated in milliseconds instead of hours of compute, and
they are accurate against that reference. Whether the reference itself reproduces
experiment is a separate, open question.

Two consequences worth keeping in mind:

- A prediction inside the applicability domain with a tight interval means *the DFT
  would likely give this number*. It does not mean a measurement would.
- Benchmarking the partition DFT against experimental data is the next planned step for
  this property.
""")

st.divider()

# ── Training data ───────────────────────────────────────────────────────────
st.markdown("## What they were trained on")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
### Source and selection

- Headgroups were reclassified from the structure with SMARTS.
- Outliers removed with a **per-headgroup Tukey fence** (k = 1.5). Headgroups sit at
  different baselines, so a single pooled fence would have penalised whichever class
  sits furthest from the overall median.

**Final training sets**

| | logKow | logKaw |
|---|---|---|
| Molecules | 567 | 530 |
| Removed as outliers | 9 | 12 |
| Held out for testing | 86 | 80 |
""")

with col2:
    st.markdown("""
### Features

Each molecule is represented by **2,060 features**:

- **Morgan fingerprint** -- radius 2, 2,048 bits
- **12 2D RDKit descriptors** -- Crippen logP, Crippen molar refractivity, TPSA,
  molecular weight, heavy atom count, rotatable bonds, H-bond acceptors, H-bond donors,
  ring count, fraction sp3, Balaban J, Bertz CT

Crippen logP is included deliberately. It is the classical additive estimate of logKow,
and it is the single strongest non-fingerprint feature in both models -- the fingerprint
bits are effectively learning the correction to it.

No solvent term and no charge term appear anywhere in the feature vector, because the
training set contains only neutral species and the targets are solvent-independent.
""")

st.divider()

# ── Model details ───────────────────────────────────────────────────────────
st.markdown("## Model details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
### Algorithm

Eight model families were scored under identical grouped cross-validation
(GroupKFold on InChIKey), and the winner by CV MAE was then tuned with Optuna.

- **logKow:** ElasticNet
- **logKaw:** Ridge

Linear models outscored XGBoost, random forest, gradient boosting and a neural network
on both targets. That is informative rather than disappointing: it says the
fingerprint-plus-descriptor representation is close to additive for partitioning, so
further gains have to come from better descriptors, not a larger model.

Prediction intervals are **conformal**, derived from the distribution of out-of-fold
residuals rather than assumed from the model.
""")

with col2:
    st.markdown("""
### Performance

Measured on held-out molecules the models never saw during training.

| | logKow | logKaw |
|---|---|---|
| Holdout MAE | 0.270 | 0.598 |
| Holdout R² | 0.913 | 0.946 |
| Cross-validated MAE | 0.296 | 0.569 |
| Cross-validated R² | 0.889 | 0.948 |
| MAE / spread of target | 0.23 | 0.15 |
| 90% interval | ±0.70 | ±1.26 |
| Observed interval coverage | 90.5% | 89.4% |

All values in log units.

Coverage sitting at 90.5% and 89.4% against a nominal 90% means the intervals are
honest -- they cover what they claim to cover.
""")

st.divider()

# ── Scope ───────────────────────────────────────────────────────────────────
st.markdown("## Molecular scope and domain")

st.error(
    "**Neutral (protonated) species only. Anions are outside the training set.** "
    "Enter the protonated acid form -- `C(=O)O`, not `C(=O)[O-]`. "
    "See the How to Use page for why."
)

st.markdown("""
**Chemical space covered**

- C1 to C16, spanning non-fluorinated through fully perfluorinated structures
- Headgroups represented: carboxylate, sulphonate, sulphonamide, phosphate,
  phosphonate, alcohol, and a large unclassified group
- Cyclic, nitrogen-containing, ether-linked and chlorinated PFAS are all present,
  so GenX-type replacements and Cl-PFESAs are in the training set, not only
  PFOA and PFOS

**Known weak spots**

- **Long chains.** Beyond C10 the logKaw error roughly doubles (0.48 to 1.03 log units)
  and interval coverage drops to 64%. Only 67 molecules sit in that range.
- **Anything far from PFAS chemistry.** The applicability domain score on the predictor
  page is the check to run before trusting a prediction on an unusual structure.

""")

st.divider()

# ── Footer ──────────────────────────────────────────────────────────────────
st.caption("Version v0.1 (Preliminary) · Last updated 2026")

##############################
# SIDE BAR #
#######################
st.sidebar.markdown(
"""
<small>
<strong>Developed by</strong><br>
<a href="https://www.linkedin.com/in/mmarciesky" target="_blank"> Dr. Mel Marciesky </a><br>

<strong>Affiliations</strong><br>
<a href="https://www.modelnglab.com/" target="_blank">Ng Lab</a><br>
<a href="https://keithlab.pitt.edu/" target="_blank">Keith Lab</a>

<br>
<strong>Model</strong><br>
Version v0.1 (Preliminary)<br>
<em>v1.0 planned — Summer 2026</em>
</small>
""",
unsafe_allow_html=True
)
