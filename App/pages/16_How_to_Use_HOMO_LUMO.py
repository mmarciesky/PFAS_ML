import streamlit as st

st.set_page_config(page_title="How to Use - HOMO-LUMO Gap", layout="wide")
st.caption("Model version: v0.2 -- parent molecules at q0, four solvents")
st.title("How to Use the HOMO–LUMO Gap Predictor")

st.markdown("""
## Overview

This tool predicts the **HOMO–LUMO gap** of a PFAS molecule in eV.

The gap is **solvent-dependent**, so you choose a solvent along with the structure. This
is the most accurate of the four electronic-property models.
""")

st.divider()

st.markdown("""
## Input

### Option 1: Single SMILES
- Enter a valid SMILES string
- Choose a solvent: gas, water, DMSO or octanol
- Both neutral and anionic species are supported, and anions are actually the
  better-predicted half

### Option 2: File upload
- CSV with a column named `SMILES`
- A `solvent` column may be included with `gas`, `water`, `dmso` or `oct` per row
""")

st.divider()

st.markdown("""
## Output explanation

- **HOMO–LUMO gap prediction**
  Predicted gap in eV

- **Lower_90 / Upper_90**
  90% conformal interval, ±0.544 eV. Calibrated on out-of-fold residuals, with observed
  coverage of 88.7% — very slightly narrow but close to its nominal value

- **In_Domain** and **AD_Score**
  Mean Tanimoto similarity to the five nearest training rows, against a threshold of
  0.637. For this model the AD score is a good guide: the molecules it flags really are
  the ones predicted worst
""")

st.divider()

st.markdown("""
## Interpreting results

**Typical accuracy is 0.19 eV** on molecules the model has never seen, with R² 0.958.
For scale, 1 kcal/mol is 0.043 eV, so this is around 4.5 kcal/mol in absolute terms —
but gaps span several eV, so relative to the property the model is the strongest of the
four.

**Anions are predicted better than neutrals** here — 0.14 eV against 0.24 eV. This is
the opposite of the dipole model, so do not carry an intuition from one to the other.

**Gas phase is the hardest environment** (0.27 eV against 0.18–0.20 for the solvated
ones). If you have a choice of environment for a screening question, the solvated
predictions are slightly more reliable.

**Small unusual molecules are the weak spot.** Benzene, CF₄ and SF₆ are among the worst
predicted, at around 2 eV. These have few close neighbours in fingerprint space, and the
AD score flags them — so check it.

**What this number is.** It is the Kohn–Sham gap from the underlying DFT, reproduced by a
surrogate model. It is **not** an experimental optical or fundamental gap. Kohn–Sham gaps
systematically underestimate fundamental gaps by an amount that depends on the
functional. Use these values for comparing molecules against each other, not for
predicting a measured absorption.
""")

st.divider()

st.markdown("""
## Limitations

- Predicts the **Kohn–Sham gap**, which is not the experimental optical or fundamental
  gap
- Small, structurally unusual molecules are predicted poorly, though the domain score
  identifies them
- Gas-phase predictions carry about 40% more error than solvated ones
- Radical species are excluded from training and are extrapolation. A radical's α/β gap
  is a different quantity and this model does not predict it
- Trained on PFAS and PFAS-like structures; unrelated chemistry will not generalise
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
