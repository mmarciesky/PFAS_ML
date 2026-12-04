import streamlit as st

st.set_page_config(page_title="About - HOMO-LUMO Gap", layout="wide")
st.caption("Model version: v0.2 -- retrained after a gating fix; parent molecules at q0")
st.title("About the HOMO–LUMO Gap Model")

st.markdown("""
## What this model predicts

The **HOMO–LUMO gap**, in eV, of a PFAS parent molecule in a chosen solvent.

This is the **best-performing** of the four electronic-property models, both in absolute
terms and relative to the spread of the property.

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

st.success(
    "**Strongest model of the four.** Holdout MAE 0.193 eV with R² 0.958, and an error "
    "of just 0.133 relative to the spread of the property — the lowest in the set."
)

st.markdown("""
### What changed in v0.2

This model was **retrained to fix a training-set error**, and the change is worth
understanding before comparing against any previously quoted number.

The earlier version selected every row carrying a HOMO–LUMO value with no filter at all.
That put **212 rows into training that should not have been there** — radical fragments
generated for the BDE workflow, all of them at q−1. A radical's gap is an α/β gap and is
not the same physical quantity as a closed-shell HOMO–LUMO gap, so the model was being
asked to fit two different properties at once.

The current model trains on 2,832 rows from 881 parent molecules, all closed-shell, all
at q0. A check in the retraining notebook confirms zero open-shell calculations remain
inside the gate.

### One caveat on interpretation

This predicts the **Kohn–Sham HOMO–LUMO gap** from the underlying DFT. That is not the
same as an experimental optical or fundamental gap — Kohn–Sham gaps systematically
underestimate fundamental gaps, and the offset depends on the functional. The model
reproduces the calculation faithfully; whether the calculation maps onto a measurable
gap is a separate question and not one this model answers.
""")

st.divider()

st.markdown("## Model Details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
### Algorithm
- **Model:** XGBoost, Optuna-tuned (50 trials)

XGBoost won the bake-off clearly — 0.218 CV MAE against 0.427 for the best linear model
and 0.597 for the neural network. The gap is strongly non-linear in these features.

### Features
**2,059 features** per row:

- **Morgan fingerprint** — radius 2, 2,048 bits
- **Solvent** one-hot — 4 columns
- **charge_class** one-hot — 2 columns
- **5 scalar descriptors** — `mw`, `fluorination_ratio`, `n_F`, `n_CF3`, `n_CF2`

This is the only one of the four models that uses the scalar descriptor block. The
order of those five columns matters at inference and is recorded in the model metadata.

### Validation
- **5-fold GroupKFold**, grouped by InChIKey
- **15% holdout**, also grouped by InChIKey

Prediction intervals are **conformal**, from out-of-fold residuals.
""")

with col2:
    st.markdown("""
### Performance

| | Cross-validation | Holdout |
|---|---|---|
| MAE (eV) | 0.212 | **0.193** |
| RMSE | 0.376 | 0.311 |
| R² | 0.944 | **0.958** |
| Rows | 2,412 | 420 |
| Molecules | 748 | 133 |

| | |
|---|---|
| Spread of target (sd) | 1.595 eV |
| MAE / spread | **0.133** |
| Better than the mean | 84% |
| 90% interval | ±0.544 eV |
| Observed coverage | 88.7% |
| Domain threshold | 0.637 |

**Reference point:** 1 kcal/mol = 0.043 eV, so 0.193 eV is roughly 4.5 kcal/mol. That is
above chemical accuracy in absolute terms, but gaps span a far wider range than bond
energies — hence the strong normalised figure.
""")

st.divider()

st.markdown("""
## Where the error sits

**By charge class**

| | n (rows) | MAE | R² | 90% coverage |
|---|---|---|---|---|
| Anionic | 904 | **0.143** | 0.914 | 93.9% |
| Neutral | 1,928 | 0.244 | 0.945 | 86.2% |

Anions are the **better** half here — the opposite of the dipole model. Anionic gaps
cluster more tightly, and the model exploits that.

**By solvent**

| Solvent | n | MAE | R² |
|---|---|---|---|
| DMSO | 403 | 0.179 | 0.944 |
| Water | 869 | 0.196 | 0.944 |
| OCT | 862 | 0.198 | 0.945 |
| Gas | 698 | 0.268 | 0.941 |

Gas phase is the hardest, and it is also the only solvent whose learning curve has not
flattened. The solvated environments are effectively saturated.

**Hardest molecules.** Small, structurally unusual species — benzene, CF₄, SF₆, and a
dibromo compound — at around 2 eV error. These are molecules with few close neighbours
in fingerprint space, and the AD score flags them correctly.
""")

st.divider()

st.markdown("""
## Molecular Scope & Domain

**Supported environments:** gas phase, implicit water, implicit DMSO, implicit octanol.

Trained on 881 parent molecules — 595 neutral, 286 anionic — across four solvents, for
2,832 rows.

**Applicability domain.** AD score is the mean Tanimoto similarity to the five nearest
training rows, against a threshold of 0.637. Unlike the dipole model, the AD score here
is a reliable guide — the hardest molecules really are the unfamiliar ones.

**Would more data help?** Less than for the other three. The overall learning curve shows
**8.7% MAE reduction per doubling**, the lowest in the set, and the solvated subsets have
flattened entirely (DMSO, octanol and water show no improvement from the last doubling).
Two places still have room: **gas-phase molecules**, and **anionic molecules**, where the
per-group curve still falls at 39% per doubling — the steepest of any group in any of the
four models.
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
