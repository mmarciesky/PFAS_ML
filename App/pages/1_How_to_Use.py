import streamlit as st

st.set_page_config(page_title="How to Use", layout="wide")
st.caption("Model version: v1.0")
st.title("How to Use")

st.markdown("""
## Overview

This tool predicts bond dissociation energies (BDEs) for PFAS molecules using a
QM-trained machine learning model. Give it a molecule and it returns a predicted BDE for
**every bond in that molecule**, each with a confidence interval and a flag saying
whether the model has seen anything like it before.

The typical use is finding which bond in a structure is weakest, and how that ordering
changes between gas phase, water and DMSO. Redox potential of deprotonated species by fluorinated bond our found to correlate with BDEs. Therefor, the lowest C-F BDE can be used as prediction for where defluorination will occur. 
""")

st.divider()

# ── Input ───────────────────────────────────────────────────────────────────
st.markdown("""
## Input

### Option 1: SMILES Input
- Enter a valid SMILES string
- The model identifies the bonds and generates one prediction per bond

Both protonated and deprotonated forms are supported.

### Option 2: File Upload
The uploaded file must be a CSV file with a **SMILES** column. A **solvent** column can
be included as well, with `gas`, `water` or `dmso` in each cell. If no solvent column is
given, the default is used.
""")

st.divider()

# ── Output ──────────────────────────────────────────────────────────────────
st.markdown("""
## Output Explanation

The results table includes:

- **BDE Prediction**
  Predicted bond dissociation energy (kcal/mol)

- **BDE_Lower_90 / BDE_Upper_90**
  90% confidence interval for the prediction, equal to the prediction ±2.45 kcal/mol.
  This is a **conformal** interval -- it was calibrated on out-of-fold residuals rather
  than assumed, and it was observed to contain the true value for 90.0% of held-out
  bonds, so the stated 90% is close to the real 90%

- **In_Domain**
  Indicates whether the input is similar to the training data
  - `True` → prediction is more reliable
  - `False` → extrapolation (use caution)

- **AD_Score**
  Applicability domain score -- the mean Tanimoto similarity to the five nearest
  training bonds, compared against a threshold of 0.705
  - Higher values → closer to training data
  - Lower values → less reliable prediction
""")

st.divider()

# ── Interpreting ────────────────────────────────────────────────────────────
st.markdown("""
## Interpreting Results

**What the numbers mean in practice**

- Typical error on molecules the model has never seen is **1.07 kcal/mol** compared to DFT.
- The 90% interval is wider than the typical error on purpose. It is built to contain
  the answer nine times out of ten, not to describe the usual case

**Comparing bonds within a molecule**

This is what the tool is best at. Ranking bonds by predicted BDE is more reliable than
any single absolute value, because the errors on bonds within one molecule tend to move
together. If two bonds are 5 kcal/mol apart the ordering is trustworthy; if they are
0.5 kcal/mol apart, treat them as tied.

**Which bonds are predicted best**

- **C–F (1.02) and C–C (0.90)** are the best-characterised types and also the most
  common, with 91% and 93% interval coverage. Most PFAS questions are about these bonds
- **C–O (1.35) and H–O (1.75)** are the weakest of the well-sampled types, and their
  interval coverage drops to 86% and 82%. Allow more room on these
- Rare bond types -- F–S, C–P, C–N, N–S -- have very few examples in the held-out set,
  so no reliable per-type accuracy can be quoted for them. Lean on the AD score for
  these rather than on the overall MAE

**Solvent**

Gas, water and DMSO are all predicted to within 0.13 kcal/mol of each other, so no
environment needs extra scepticism relative to the others.

**General rules**

- Predictions within the domain (`In_Domain = True`) are generally more reliable
- Wider confidence intervals indicate higher uncertainty
- Use caution when evaluating molecules outside the training domain
""")

st.divider()

# ── Limitations ─────────────────────────────────────────────────────────────
st.markdown("""
## Limitations

- Model is trained on PFAS and PFAS-like structures, spanning 642 unique parent molecules
- Predictions may not generalize to unrelated chemistries
- Only gas phase, implicit water and implicit DMSO are supported. 1-Octanol is in the
  database but was not used for BDEs
- Uncertainty reflects model confidence relative to training DFT data, not absolute
  experimental error (see About for more information)
- Only single-bond homolytic cleavage is represented. The fragmentation that generated
  the training data does not break rings or multiple bonds, so neither does the model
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
