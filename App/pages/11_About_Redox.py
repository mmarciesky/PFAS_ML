import streamlit as st

st.set_page_config(page_title="About - Redox Potentials", layout="wide")
st.caption("Model version: v0.2 -- aqueous, parent molecules at q0")
st.title("About the Redox Potential Models")

st.markdown("""
## What these models predict

Two models, trained on DFT-calculated redox potentials from the PFAS Quantum Chemistry
Database:

- **Oxidation potential** — V vs SHE, in water
- **Reduction potential** — V vs SHE, in water

Both are **aqueous only**. Redox potentials are referenced against the standard hydrogen
electrode, which is an aqueous reference, so there is no solvent to choose on the
predictor page.

<br>

<strong>Model Version</strong><br>
v0.2<br>
<em>v1.0 planned — Summer 2026</em>

<br>

<strong>Underlying Data and QM methodology</strong><br>
<a href="https://github.com/mmarciesky/PFAS_Database" target="_blank">
PFAS Quantum Chemistry Database
</a>
""", unsafe_allow_html=True)

st.divider()

st.markdown("## Where these models currently sit")

st.info(
    "**These are not the same model twice.** Oxidation is strong; reduction is a "
    "screening tool. They were built by an identical pipeline on training sets of "
    "almost identical size, and they did not come out the same. The sections below "
    "treat them separately for that reason."
)

st.markdown("""
The training sets grew substantially in v0.2. An earlier version of this page described
roughly 30 molecules per target; the current models are trained on **812 and 830
molecules**, which is why every number here differs from what the app reported before.

Both models now have a held-out test set - 122 molecules for oxidation, 124 for reduction. Earlier versions did not. With this many molecules, holding 15% back would
leave too few to evaluate on honestly, so both report **grouped cross-validation only**.
That is a weaker form of evidence than the BDE or partition models, which do have
holdouts, and it should be stated whenever these numbers are quoted.
""")

st.divider()

st.markdown("## Model Details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
### Algorithm
- **Model:** XGBoost, Optuna-tuned (30 trials)

XGBoost won a bake-off against Ridge, Lasso, ElasticNet, random forest, gradient
boosting and a neural network, scored under identical grouped cross-validation.

### Features
**2,050 features** per molecule:

- **Morgan fingerprint** — radius 2, 2,048 bits
- **charge_class** one-hot — 2 columns

No solvent term, because both models are water-only.

### Validation
- **5-fold GroupKFold**, grouped by InChIKey
- **No holdout** — too few molecules to spare

Prediction intervals are **conformal**, built from out-of-fold residuals.
""")

with col2:
    st.markdown("""
### Performance

| | Oxidation | Reduction |
|---|---|---|
| Molecules | 812 | 830 |
| Holdout MAE (V) | **0.233** | **0.243** |
| Holdout RMSE | 0.387 | 0.334 |
| Holdout R² | **0.870** | **0.704** |
| Spread of target (sd) | 1.084 | 0.749 |
| MAE / spread | 0.190 | 0.365 |
| Better than the mean | 77% | 46% |
| 90% interval | ±0.537 | ±0.723 |
| Observed coverage | 89.9% | 90.0% |
| Domain threshold | 0.367 | 0.358 |

**Read the MAE / spread row, not the MAE row.** The two raw MAEs look close, but
reduction potentials span a narrower range in this dataset, so the same absolute error
is a much weaker model. Oxidation explains 88% of the variance; reduction explains 66%.

**Reference points**

- 1 kcal/mol for a one-electron process = 0.043 V
- DFT reproduces experimental redox potentials to roughly 0.1–0.3 V
""")

st.divider()

st.markdown("""
## Where the error sits

**Oxidation, by charge class**

| | n | MAE | R² | 90% coverage |
|---|---|---|---|---|
| Neutral | 548 | 0.235 | 0.897 | 87.8% |
| Anionic | 264 | 0.146 | 0.661 | 94.3% |

Anions have the lower absolute error but the worse R², because anionic oxidation
potentials cluster in a narrower band — there is less variance available to explain.

**Reduction, by charge class**

| | n | MAE | R² | 90% coverage |
|---|---|---|---|---|
| Anionic | 279 | 0.280 | 0.651 | 88.5% |
| Neutral | 551 | 0.270 | 0.641 | 90.7% |

Reduction is uniformly mediocre rather than failing on any particular subset, which
suggests the limitation is the representation or the data volume, not one awkward class
of molecule.

**Hardest molecules.** Both models struggle with the same unusual structures — SF₆, and
a hypofluorite carboxylate (`O=C([O-])C(F)(F)OF`) that also produced bad BDEs. These are
chemistry the training set contains one example of.
""")

st.divider()

st.markdown("""
## Molecular Scope & Domain

- **Aqueous only.** Both models are trained and valid in water
- **Parent molecules at q0**, neutral and anionic — see the gating note below
- Trained on PFAS and PFAS-like structures; predictions outside that space are
  extrapolation

**Applicability domain.** Each prediction carries an AD score — mean Tanimoto similarity
to the five nearest training molecules — checked against a threshold of 0.367
(oxidation) or 0.358 (reduction). These thresholds are lower than the dipole and
HOMO–LUMO models' 0.62-0.64 because the redox training sets have one row per molecule rather
than one per solvent, so the fingerprint neighbourhood is sparser.

**Would more data help? Yes, substantially.** Grouped learning curves show MAE still
falling at **13% per doubling for oxidation** and **23% per doubling for reduction**,
with no sign of flattening. Reduction in particular is data-limited rather than
method-limited — it is the single model in the set that would benefit most from more
molecules.
""")

st.divider()

st.markdown("""
## What it was trained on

All four electronic-property models share one gating rule, applied to `main_table`:

- **Parent molecules only** — radical fragments, which exist in the database for the
  BDE workflow, are excluded
- **q0 only** — no calculation carrying an excess charge on top of the SMILES

`q0` refers to **excess** charge, not total charge. An anionic SMILES at q0 is that
anion with no extra electron added, so **anions are included** — they are simply
represented by their own structure rather than by adding charge to a neutral one. Charge
enters the model as `charge_class`, derived from the formal charge of the structure with
`Chem.GetFormalCharge`.

This matters because it is what was fixed in the v0.2 retrain. The previous version of
the HOMO–LUMO model selected every row with a value and no filter at all, which put
radical fragments and q−1 calculations into the training set.
""")

st.divider()
st.caption("Version v0.2 · Last updated 2026")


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
