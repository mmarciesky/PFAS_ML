import streamlit as st

st.set_page_config(page_title="About - Dipole Moment", layout="wide")
st.caption("Model version: v0.2 -- parent molecules at q0, four solvents")
st.title("About the Dipole Moment Model")

st.markdown("""
## What this model predicts

The **gas-phase or solvated dipole moment**, in Debye, of a PFAS parent molecule.

Unlike the partition coefficients, this is a **solvent-dependent** property — the same
molecule has a different dipole moment in gas, water, DMSO and octanol, and the model
takes the solvent as an input.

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

st.markdown("## Where this model currently sits")

st.warning(
    "**This is the weakest of the four electronic-property models in a specific way: "
    "it is much worse on anions than on neutrals.** 0.66 D for neutral molecules, "
    "1.50 D for anionic ones. The headline figure of 0.93 D is an average across two "
    "regimes that behave quite differently, and it should not be quoted on its own."
)

st.markdown("""
It is also the one model in the set where **the machine learning, not the quantum
chemistry, is the limiting factor**. Hybrid DFT typically reproduces CCSD(T) dipole
moments to within 0.15–0.30 D. At 0.93 D the model is several times less accurate than
the calculation it is reproducing — so unlike the HOMO–LUMO and redox models, improving
this one is a modelling problem rather than a data-quality one.

**Why.** A dipole moment is a geometric quantity: it depends on the three-dimensional
arrangement of charge, not just on which atoms are bonded to which. Morgan fingerprints
encode connectivity and nothing else. For a neutral molecule the connectivity is a
reasonable proxy; for a charged, highly polarisable headgroup on a long fluorinated
chain, it is not. That is exactly where the model fails worst.
""")

st.divider()

st.markdown("## Model Details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
### Algorithm
- **Model:** XGBoost, Optuna-tuned (50 trials)

XGBoost won a bake-off over Ridge, Lasso, ElasticNet, random forest, gradient boosting
and a neural network. The margin over the neural network was narrow — the network had a
slightly better R² — so this choice is not strongly held.

### Features
**2,054 features** per row:

- **Morgan fingerprint** — radius 2, 2,048 bits
- **Solvent** one-hot — 4 columns (gas, water, DMSO, octanol)
- **charge_class** one-hot — 2 columns

### Validation
- **5-fold GroupKFold**, grouped by InChIKey
- **15% holdout**, also grouped by InChIKey

Grouping matters here: a molecule contributes up to four rows, one per solvent. A random
row split would put the same molecule on both sides and inflate the score.

Prediction intervals are **conformal**, from out-of-fold residuals.
""")

with col2:
    st.markdown("""
### Performance

| | Cross-validation | Holdout |
|---|---|---|
| MAE (Debye) | 1.208 | **0.927** |
| RMSE | 1.895 | 1.385 |
| R² | 0.897 | **0.943** |
| Rows | 2,412 | 420 |
| Molecules | 747 | 132 |

| | |
|---|---|
| Spread of target (sd) | 5.903 D |
| MAE / spread | 0.205 |
| Better than the mean | 73% |
| 90% interval | ±3.016 D |
| Observed coverage | 90.5% |
| Domain threshold | 0.622 |

**Reference point:** hybrid DFT reproduces CCSD(T) dipole moments to roughly 0.15–0.30 D.
""")

st.divider()

st.markdown("""
## Where the error sits

**By charge class — the dominant effect**

| | n (rows) | MAE | R² | 90% coverage |
|---|---|---|---|---|
| Neutral | 292 | **0.664** | 0.722 | 92.5% |
| Anionic | 134 | **1.501** | 0.886 | 91.8% |

Anions are roughly three times worse, and only 77% of them fall inside the interval that
claims to hold 90%. Per-charge-class quantiles are now used, which fixed this: coverage is 91.8% on anions and 92.5% on neutrals, against 84% and 97% under a single shared quantile.

**By solvent**

| Solvent | n | MAE | Neutral | Anionic |
|---|---|---|---|---|
| Gas | 698 | 0.814 | 0.615 | 1.581 |
| DMSO | 403 | 1.147 | 0.471 | 1.905 |
| OCT | 862 | 1.319 | 0.898 | 2.175 |
| Water | 869 | 1.442 | 0.944 | 2.457 |

The solvent ordering is physically sensible — gas phase is easiest, and error grows with
the polarity of the environment, which is where induced polarisation matters most. But
the charge split is the larger effect in every solvent.

**Hardest molecules.** The five worst are all perfluorinated phosphonates and phosphates
carrying `[O-]`, with mean errors of 7–16 D. A doubly charged phosphonate head on a C8
fluorinated chain is the single hardest case in the set.
""")

st.divider()

st.markdown("""
## Molecular Scope & Domain

**Supported environments:** gas phase, implicit water, implicit DMSO, implicit octanol.

Trained on 881 parent molecules — 595 neutral, 286 anionic — across those four solvents,
for 2,832 rows in total.

**Applicability domain.** Each prediction carries an AD score, the mean Tanimoto
similarity to the five nearest training rows, checked against a threshold of 0.622.
Note that the AD score will not catch the anionic weakness described above: an anionic
phosphonate can sit comfortably inside the domain and still be predicted badly, because
the problem is the representation rather than unfamiliarity.

**Would more data help? Yes — 19% MAE reduction per doubling**, and the anionic subset
alone improves at 24% per doubling. More anionic molecules is the highest-value addition
for this model. The deeper fix is three-dimensional descriptors, since the current
feature set cannot see molecular geometry at all.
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
