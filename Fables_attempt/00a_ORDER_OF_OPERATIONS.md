# Why each step ran, and in what order

A record of the sequence, so the reasoning is auditable alongside the numbers.

## The thing that confuses the order

Computing a minimum detectable effect **requires fitting models on the real
endpoint**. The floor is not a formula you evaluate; it is the measured wobble
in paired errors. To measure that wobble you must fit a baseline, fit a
comparison, and watch how much the difference moves when nothing real changed.

So "do the MDE first" and "fit LD50 models" are not two different plans. The
second is how you do the first. What makes it an MDE study rather than a
modelling study is the **null arm** — a comparison built from shuffled
features, which cannot help, so whatever spread it shows is pure noise.

## The steps

**1. Move the folder.** `Fables_attempt` went from Desktop to
`Documents\ML`, beside `App`, `Data` and `ML_Models`.
*Why:* scripts resolve relative paths from the project root, and your own
`predict.py` and `property_utils.py` assume that layout.

**2. Read your own pipeline code before running anything.**
`predict.py`, `src/bde_utils.py`, `src/property_utils.py`,
`App/partition_utils.py`.
*Why:* a feature vector assembled in the wrong order produces confident
nonsense. I needed your definition of the features, not my guess at it.

**3. `01_verify_assets.py` — do the models load and get the right widths?**
*Why:* this gate comes before every other number. A model fed the wrong
feature count still predicts; it just predicts garbage. All seven passed.
*Byproduct:* found that `predict.py` loads the August BDE model, not October's.

**4. `02_bde_audit.py` — audit the BDE model.**
*Why:* you asked me to make sure I had the right models, and I had earlier
questioned whether the R² of 0.984 was real or an artifact of bond-type
separation. That question had to be settled before the BDE model could be
trusted as an input anywhere. It settled against me — the model is strong.
*Not part of the MDE.* This was the separate audit item from our earlier
exchange.

**5. `03_profile_labels.py` — inventory the label files.**
*Why:* the MDE depends on the labels, so I had to know what endpoints exist,
which have SMILES, and which have repeat measurements.

**6. `04_label_noise.py` — measure label noise.**
*Why:* this is the first genuine MDE input. Repeat measurements of the same
chemical give the noise directly: 0.322 log units, so an irreducible MAE near
0.243. Without it, no later number can be judged as large or small.

**7. `05_build_matrix.py` — assemble one table.**
*Why:* the MDE needs a defined molecule set, a baseline feature set, the
candidate features, and structural clusters for splitting and resampling.
Pure preparation; nothing is fitted.
*Byproduct:* the domain coverage numbers — 2% to 6% — which turned out to
matter more than anything else here.

**8. `06_mde.py` — the MDE itself.**
*Why:* fit baseline, treatment and null on identical folds and seeds. The
null-versus-baseline spread **is** the floor. This is the step that needs
LD50 models, and the reason models got fitted at all.

**9. `07_contrasts.py` — separate the three contrasts.**
*Why:* reviewing step 8 I found a flaw in my own reading. Adding six useless
columns makes a tree model slightly worse, so treatment-versus-baseline mixes
information with dilution cost. The null arm separates them. Nothing was
refitted — this reuses saved per-molecule errors.

## Where I went past the brief

Step 8 fitted a **treatment** arm as well as baseline and null. Strictly, the
MDE needs only baseline and null. I added the treatment arm because it shares
the same folds and seeds, costs a third more compute, and answers the real
question in the same units as the floor — so "is it powered" and "what is the
answer" arrive together instead of a week apart.

That was my judgment call, not your instruction. If you would rather have seen
the floor alone before any real comparison ran, say so and I will keep future
steps narrower.

## What has NOT been done

- BDE features have never been tested as toxicity inputs. Your strongest model
  is still untested on this endpoint.
- The evaluation set still uses `has_F`, which is not PFAS.
- No endpoint other than rat oral LD50 has been touched.
- No model has been retrained or improved. Nothing measured so far says
  precision is the bottleneck, so retraining would be premature.
