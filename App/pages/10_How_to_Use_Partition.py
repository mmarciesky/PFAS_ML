import streamlit as st

st.set_page_config(page_title="How to Use - Partition Coefficients", layout="wide")
st.caption("Model version: v1.0")
st.title("How to Use the Partition Coefficient Predictor")

st.markdown("""
## Overview

This tool predicts two partition coefficients for a PFAS molecule:

- **logKow** -- octanol-water. Higher means more lipophilic.
- **logKaw** -- air-water. Lower means less volatile.

Both come from models trained on DFT calculations. One SMILES gives one pair of numbers
-- these are molecule-level properties and do not change with solvent, so there is no
solvent to select on this page.
""")

st.divider()

# ── The thing to get right ──────────────────────────────────────────────────
st.markdown("## Enter the Protonated/Neutral Form of the PFAS")

st.error(
    "**These models are for neutral (protonated) species only. Do not enter anions. Protonated PFAS will give true partion coefficient values.**\n\n"
)


st.divider()

# ── Input ───────────────────────────────────────────────────────────────────
st.markdown("""
## Input

### Option 1: Single SMILES
- Enter one valid SMILES string for the **neutral** molecule
- The structure is drawn back to you -- check it is what you meant before reading the numbers

### Option 2: File upload
- CSV with a column named `SMILES`
- One molecule per row, neutral forms
- Any `solvent` column is ignored. These properties are solvent-independent, so there is
  nothing for it to select
""")

st.divider()

# ── Output ──────────────────────────────────────────────────────────────────
st.markdown("""
## Output explanation

For a single SMILES you get both coefficients with their intervals and domain status.
For a batch the results table contains:

- **logKow_pred / logKaw_pred**
  The predicted partition coefficients, in log units

- **logKow_lower_90 / logKow_upper_90** (and the logKaw pair)
  90% conformal prediction interval. These are calibrated from out-of-fold residuals,
  and were observed to cover 90.5% (logKow) and 89.4% (logKaw) of held-out molecules --
  so the stated 90% is close to the real 90%

- **logKow_in_domain / logKaw_in_domain**
  Whether the molecule resembles the training set
  - `True` -- prediction is more reliable
  - `False` -- extrapolation, use caution

- **logKow_ad_score / logKaw_ad_score**
  Applicability domain score: mean Tanimoto similarity to the five nearest training
  molecules
  - Higher -- closer to training data
  - Lower -- less reliable

- **charged**
  `True` means the molecule carried a net formal charge. **Any row flagged here should
  be re-run as the neutral form.** The prediction is not valid as-is

- **headgroup**
  The headgroup detected from the structure, for reference
""")

st.divider()

# ── Interpreting ────────────────────────────────────────────────────────────
st.markdown("""
## Interpreting results

- Typical accuracy on molecules the model never saw is **±0.27 log units for logKow**
  and **±0.60 for logKaw**. The 90% intervals are wider than that by design -- they are
  meant to contain the answer 9 times out of 10, not to state the typical error
- A wide interval together with a low AD score means the model is telling you it does
  not know this molecule. Believe it
- **Long perfluorinated chains are the weak case.** Beyond about C10 the logKaw error
  roughly doubles and only 64% of those molecules fall inside their stated 90% interval.
  Treat logKaw on long chains as a screening number
- logKow is more reliable than logKaw in absolute terms, but logKaw spans a much wider
  range, so relative to the spread of the property logKaw is actually the better-behaved
  model
""")

st.divider()

# ── Limitations ─────────────────────────────────────────────────────────────
st.markdown("""
## Limitations

- **The underlying DFT is not yet benchmarked against experiment.** This is the one
  property in the database where that is still outstanding. The error figures describe
  agreement with the calculation, not with measurement -- see the About page
- Trained on PFAS and PFAS-like structures; predictions on unrelated chemistry are
  unlikely to generalise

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
Version v0.1 (Preliminary)<br>
<em>v1.0 planned — Summer 2026</em>
</small>
""",
unsafe_allow_html=True
)
