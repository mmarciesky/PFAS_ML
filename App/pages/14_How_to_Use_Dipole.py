import streamlit as st

st.set_page_config(page_title="How to Use - Dipole Moment", layout="wide")
st.caption("Model version: v0.2 -- parent molecules at q0, four solvents")
st.title("How to Use the Dipole Moment Predictor")

st.markdown("""
## Overview

This tool predicts the **dipole moment** of a PFAS molecule in Debye.

The dipole moment is **solvent-dependent** — the same molecule gives a different answer
in gas phase, water, DMSO and octanol — so you choose a solvent along with the structure.
""")

st.divider()

st.error(
    "**Check the charge of your molecule before trusting the number.** "
    "This model predicts neutral molecules to 0.66 D but anionic molecules only to "
    "1.50 D. If your SMILES carries a negative charge, expect roughly twice the "
    "error, and note that the applicability domain score will not warn you."
)

st.markdown("""
## Input

### Option 1: Single SMILES
- Enter a valid SMILES string
- Choose a solvent: gas, water, DMSO or octanol
- Both neutral and anionic species are supported and both are in the training set — but
  see the accuracy difference above

### Option 2: File upload
- CSV with a column named `SMILES`
- A `solvent` column may be included with `gas`, `water`, `dmso` or `oct` per row
""")

st.divider()

st.markdown("""
## Output explanation

- **Dipole prediction**
  Predicted dipole moment in Debye

- **Lower_90 / Upper_90**
  90% conformal interval, ±3.016 D. Calibrated on out-of-fold residuals and observed to
  cover 90.5% overall — but only **77% for anionic molecules**, so for those the interval
  is narrower than it should be

- **In_Domain** and **AD_Score**
  Mean Tanimoto similarity to the five nearest training rows, against a threshold of
  0.622. This catches unfamiliar structures; it does **not** catch the anionic problem
""")

st.divider()

st.markdown("""
## Interpreting results

**Know which regime you are in.** This is the first thing to establish:

| Your molecule | Typical error | Interval behaviour |
|---|---|---|
| Neutral | 0.66 D | 92.5% fall inside the per-class 90% interval |
| Anionic | 1.50 D | 91.8% fall inside the per-class 90% interval |

**Solvent affects accuracy too.** Gas phase is the most reliable (0.81 D), then DMSO
(1.15), octanol (1.32) and water (1.44). The pattern follows environment polarity, which
is physically reasonable — more polar environments mean more induced polarisation for the
model to capture from connectivity alone.

**Worst case: charged phosphorus headgroups.** Perfluorinated phosphonates and phosphates
with `[O-]` are the hardest molecules in the training set, with errors of 7–16 D. If you
are working on those, treat predictions as indicative only.

**Comparisons are safer than absolutes.** Ranking several molecules in the same solvent
and the same charge state is more reliable than any single predicted value, because the
systematic part of the error is shared.

**Context for the numbers.** Hybrid DFT reproduces high-level reference dipole moments to
about 0.15–0.30 D. The model's 0.93 D is several times that, so for this property the
machine learning layer — not the quantum chemistry — is what limits you.
""")

st.divider()

st.markdown("""
## Limitations

- **Anions are predicted roughly three times worse than neutrals**, and the uncertainty
  interval understates it
- A dipole moment depends on three-dimensional geometry, and the model's features encode
  only two-dimensional connectivity. This is a structural limitation of the current
  representation, not something more training data fully fixes
- Radical species are excluded from training and are extrapolation
- Trained on PFAS and PFAS-like structures; unrelated chemistry will not generalise
- Only the four listed solvents are supported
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
