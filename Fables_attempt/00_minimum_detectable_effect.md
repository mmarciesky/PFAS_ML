# Minimum detectable effect (MDE) — what it is and what to do if it fails

## The problem it solves

You want to know: do my DFT/ML features improve a downstream model?
You measure MAE(baseline) and MAE(baseline + features), and take the difference.

That observed difference = true effect + noise.

Noise comes from three places:
1. Which molecules happened to land in the test set
2. Experimental error in the endpoint labels themselves
3. Model training randomness (seed, init, fold composition)

MDE = the smallest TRUE effect this experiment would reliably detect
(conventionally 80% of the time, two-sided alpha = 0.05) given that noise.

The useful property: MDE depends only on the noise structure, not on the
effect. So it can be computed BEFORE running the comparison.

## Rough arithmetic

For a paired comparison (same molecules, same folds, same seeds):

    SE = SD(per-molecule difference in absolute error) / sqrt(n_clusters)
    MDE ~= 2.8 * SE

The paired SD is much smaller than the raw error SD, because both models
fail on the same hard molecules. Pairing is what makes this affordable.

Example: n = 200 clusters, paired SD = 0.25 log units
    SE  = 0.25 / sqrt(200) = 0.018
    MDE = 2.8 * 0.018      = ~0.05 MAE units

Read: a true gain of 0.05 or more gets caught. A true gain of 0.02 gets
missed most of the time.

## Why this matters more than it sounds

A null result from an underpowered experiment is UNINFORMATIVE, not negative.
Without the MDE you cannot tell these apart:

  - the features genuinely do not help
  - the features help, but the experiment cannot see it

Both produce the same output: "no significant improvement."

## If the MDE comes back too high

Two separate levers. More DFT data only moves the second one.

### Lever A — lower the noise floor
  1. Better pairing: same folds/seeds/molecules, paired differences,
     cluster bootstrap. FREE, often the biggest single cut to SE.
  2. Label curation: single assay/protocol, drop aggregated and
     multi-species records. Cheap; usually beats collecting more.
  3. More endpoint labels: scales as 1/sqrt(n), so halving the MDE needs
     4x the molecules. Rarely available.
  4. Change endpoint: pick one with cleaner labels. Cheapest big lever.

### Lever B — raise the true effect
  5. Less noisy features (this is where more DFT data acts)
  6. An endpoint where the features are mechanistically central

## The decision test: ground truth vs surrogate (the "ceiling test")

Run the comparison twice on the subset that has measured DFT values:
once feeding GROUND-TRUTH DFT, once feeding SURROGATE ML predictions.

  - Ground truth fails too  -> problem is RELEVANCE.
                               More DFT data is wasted money.
                               Change the endpoint.

  - Ground truth works, surrogate fails -> problem is PRECISION.
                               More DFT data is exactly the fix.
                               Target the steepest learning curves.

From the learning curves in ML_Models/learning_curve_summary.csv, MAE
reduction per doubling of training data:

    reduction_potential   22.5%
    dipole_moment         18.9%
    oxidation_potential   13.2%
    homo_lumo_gap          8.7%   (near saturation)

And by charge class (group_learning_gains.csv), anionic species are far
steeper: gap 38.9%, oxidation 31.6%. If precision is the bottleneck,
anionic redox is where DFT cycles buy the most.

## Order of attack

    pairing (free) -> label curation (cheap) -> ceiling test (cheap)
    -> endpoint choice (strategic) -> more DFT (expensive, only if the
       ceiling test says precision)
