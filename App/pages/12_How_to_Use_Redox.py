import streamlit as st

st.set_page_config(page_title="How to Use - Redox Potentials", layout="wide")
st.caption("Model version: v0.2 -- aqueous, parent molecules at q0")
st.title("How to Use the Redox Potential Predictor")

st.markdown("""
## Overview

This tool predicts aqueous **oxidation** and **reduction** potentials (V vs SHE) for a
PFAS molecule. One SMILES returns both.

Both models are water-only, so there is no solvent to select — redox potentials are
referenced against the standard hydrogen electrode, which is an aqueous reference.
""")

st.divider()

st.warning(
    "**Oxidation and reduction are not equally reliable.** Oxidation is a strong model "
    "(R² 0.87). Reduction is a screening tool (R² 0.70) — useful for ranking molecules, "
    "not for quoting a number. Treat the two outputs differently."
)

st.markdown("""
## Input

### Option 1: Single SMILES
- Enter a valid SMILES string
- Both neutral and anionic forms are supported, and both are in the training set. Enter
  whichever species you actually want the potential for — they are different molecules
  electronically and the model treats them as such

### Option 2: File upload
- CSV with a column named `SMILES`
- One molecule per row
- No solvent column is needed; both models are aqueous
""")

st.divider()

st.markdown("""
## Output explanation

- **Oxidation / Reduction prediction**
  Predicted potential in volts vs SHE

- **Lower_90 / Upper_90**
  90% conformal prediction interval — ±0.537 V for oxidation, ±0.723 V for reduction.
  These were calibrated on out-of-fold residuals and observed to cover 89.9% and 90.0%
  of predictions, so the stated 90% is close to the real 90%

- **In_Domain**
  Whether the molecule resembles the training set
  - `True` → prediction is more reliable
  - `False` → extrapolation, use caution

- **AD_Score**
  Mean Tanimoto similarity to the five nearest training molecules, compared against a
  threshold of 0.367 (oxidation) or 0.358 (reduction)
""")

st.divider()

st.markdown("""
## Interpreting results

**Oxidation potential — usable as a number**

Typical error is 0.23 V, against a property spanning about 1.1 V of standard deviation.
For scale, 1 kcal/mol for a one-electron process is 0.043 V, and DFT itself reproduces
experimental redox potentials to roughly 0.1–0.3 V. The model's error is therefore
comparable to the uncertainty of the calculation it reproduces.

**Reduction potential — usable as a ranking**

Typical error is 0.24 V against a property with only 0.75 V of spread. The model beats
predicting the average by 46%, which is real but modest. Use it to sort molecules into
"more" and "less" easily reduced; do not quote a single predicted value as though it
were a calculated one.

**The ±0.72 V interval on reduction is wide for a reason.** It is honest. If that
interval is too wide to answer your question, the answer from this model is that it
cannot answer your question.

**Charge state matters and is yours to choose.** A PFAS carboxylate and its conjugate
acid have different redox potentials, and both are in the training set. The model reads
the charge from your SMILES, so entering `C(=O)O` and `C(=O)[O-]` will legitimately give
different answers. Pick the species relevant to your conditions.
""")

st.divider()

st.markdown("""
## Limitations

- **Aqueous only.** No gas-phase, DMSO or octanol redox predictions
- **No held-out test set.** Both models report cross-validation only — 812 and 830
  molecules is too few to hold a meaningful fraction back. This is weaker evidence than
  the BDE or partition models provide
- **Reduction is weak.** R² 0.70 and only 46% better than predicting the mean
- Radical species are excluded from training and are extrapolation
- Unusual single-example chemistry (SF₆, hypofluorites) is predicted poorly by both
  models
- Uncertainty reflects model confidence relative to the training DFT, not absolute
  experimental error
""")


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
Version v0.2<br>
<em>v1.0 planned — Summer 2026</em>
</small>
""",
unsafe_allow_html=True
)
