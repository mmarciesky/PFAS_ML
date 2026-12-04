# Lab notebook — can these DFT features earn their place?

Every step I run lands in this folder as a script. Every script writes a
report. Nothing here changes your existing files. You can re-run any of it
and get the same numbers.

## The question, stated plainly

You built a DFT pipeline and seven ML models that predict its output. You want
to know whether those predictions make a *useful* model better — a toxicity
model, a degradation model, something that matters. So far the answer has come
back murky, and murky answers have sent you in circles.

Murky answers usually mean one of two things. Either the features do not help,
or the experiment cannot see whether they help. Those two look identical from
the outside. Both print "no significant improvement." Telling them apart is
the whole job of the next few steps.

So I work backwards. Before testing the features, I measure the experiment
itself. How much noise sits in the labels? How small an improvement could this
setup detect at all? Answer those first, and every later result becomes
readable.

---

## Step 1 — Do the models load, and do they get the features they expect?

Script: `01_verify_assets.py` → `reports/01_assets.txt`

A model that receives the wrong number of features still predicts. It just
predicts garbage, confidently. So I opened all seven models, asked each how
many features it wanted, built that many with your own helper code, and
compared the counts.

All seven load. All seven widths match.

| model | trained | features | width OK |
|---|---|---|---|
| BDE (XGBoost) | 2026-10-01 | 6147 | yes |
| dipole_moment | 2026-11-06 | 2240 | yes |
| homo_lumo_gap | 2026-10-01 | 2059 | yes |
| oxidation_potential | 2026-10-02 | 2050 | yes |
| reduction_potential | 2026-11-06 | 2236 | yes |
| logKow (ElasticNet) | 2026-10-01 | 2060 | yes |
| logKaw (Ridge) | 2026-10-01 | 2060 | yes |

I probed each with neutral PFOA. Every model answered, every answer landed in
a physically sensible range, and every molecule came back in domain.

**One thing to fix.** Two folders hold a file named
`xgboost_bde_model_optimized.pkl`:

- `ML_Models/` — trained 2026-08-15, 7,241 samples, holdout MAE 1.357
- `ML_Models/ML_Models/` — trained 2026-10-01, 10,444 samples, holdout MAE 1.065

`predict.py` defaults to `model_dir='ML_Models'`. Run it from the project root
and it loads the **August** model — the weaker one. Your production script has
been serving the older model. One-line fix, but worth knowing.

Everything below uses the October model.

---

## Step 2 — Auditing the BDE model

Script: `02_bde_audit.py` → `reports/02_bde_audit.txt`, `oof/bde_oof_predictions.csv`

I retrained from scratch: your saved hyperparameters, 5 folds, grouped by
parent molecule so no parent sits in both train and test. 12,142 bonds, 642
parents, 8 seconds a fold on your 5080.

### Question 1 — Is the headline number real?

Yes.

| | MAE | R² |
|---|---|---|
| your metadata reports | 1.145 | 0.984 |
| my independent run | **1.036** | **0.984** |

I got slightly better, which is what a different fold split does. The number
holds.

### Question 2 — What was `baseline_cv_mae = 1.389`?

I flagged this earlier and guessed wrong. Here is what I thought: a baseline
of 1.389 against a model at 1.145 would mean the model beats its baseline by
only 17%, and the spectacular R² would be mostly the gap between bond types —
C–F bonds are simply stronger than C–C bonds, and any model that learns that
one fact scores well.

So I measured the baselines instead of guessing:

| predictor | MAE | R² |
|---|---|---|
| predict the training mean | 13.384 | −0.000 |
| predict the mean for that bond type | 4.679 | 0.847 |
| predict the mean for bond type × solvent | 4.612 | 0.849 |
| **your model** | **1.036** | **0.984** |

None of them is 1.389. So that number came from somewhere else in the Optuna
notebook — almost certainly an untuned model, meaning it measured what
hyperparameter tuning bought you, not how hard the problem is.

**I was wrong, and the correction matters.** Bond-type lookup does get you
R² = 0.847. But your model cuts the remaining error by 78% on top of that —
from 4.679 down to 1.036, a 4.5-fold reduction. The model is not coasting on
bond types. It is doing real chemistry.

### Question 3 — Does it pick the same weakest bond as DFT?

Nobody had measured this, and it is the only question your platform actually
asks. Absolute accuracy is beside the point. "Which bond breaks first" is the
point.

Out of sample, per parent molecule and solvent:

| | groups | top-1 correct | median within-molecule ρ |
|---|---|---|---|
| all bonds | 1,336 | **91.7%** | 0.996 |
| C–F bonds only | 1,052 | **90.1%** | 1.000 |

And when it misses, it barely misses. The bond it wrongly names sits a median
of 0.88 kcal/mol above the true weakest — 0.49 kcal/mol for C–F. At that
distance the two bonds are chemically interchangeable.

This is your strongest asset by a wide margin, and this table is the figure
that should represent it.

Where it struggles: C–P (MAE 2.58, n=68), C–Cl (2.14, n=58), H–O (1.97),
F–S (11.10, n=6 — ignore it, there is no data there).

---

## Step 3 — What labels exist on this machine?

Script: `03_profile_labels.py` → `reports/03_labels.txt`

I read only the raw public datasets. No notebooks, no derived result files.

| file | rows | has SMILES | endpoint |
|---|---|---|---|
| `Acute_Oral_Toxicity.xlsx` | 16,839 | no (CASRN) | **record-level** rat oral LD50 |
| `ldtoxdb-classified.csv` | 13,329 | yes (`SMI`) | NeglogLD50, sd 0.882 |
| `rats_dataset.xlsx` | 307 | yes | pLD50, sd 1.163, curated |
| `mice_dataset.xlsx` | 133 | yes | pLD50 — mouse, exclude |
| `Data_3.xlsx` | 5,826 | no | log LD50 |
| `MOES.xlsx` | 8,476 | no | logLD50 mmol/kg |
| `pfas8k-classified.csv` | 7,882 | yes | no endpoint — structures only |

`Acute_Oral_Toxicity.xlsx` turned out to be the prize. It is one row per
published measurement, with a reference and a record ID. That means repeats —
and repeats are the only honest way to measure label noise.

---

## Step 4 — How noisy is a rat oral LD50?

Script: `04_label_noise.py` → `reports/04_label_noise.txt`,
`labels/ld50_rat_oral_aggregated.csv`

I filtered to clean, single-substance, uncensored LD50 values and reported the
attrition at every step so none of it hides:

```
Endpoint == LD50                   16,839 -> 13,624
Species == Rat                     13,624 -> 13,621
Route == Oral                      13,621 -> 13,621
Response numeric and > 0           13,621 -> 13,485
Units == mg/kg                     13,485 -> 13,485
uncensored (no >, <)               13,485 ->  9,206     <-- 4,279 lost here
not a mixture                       9,206 ->  9,206
Percent Active >= 99                9,206 ->  8,759
CASRN present                       8,759 ->  8,759
```

That censoring step deserves a note. 3,855 records read "> 5000 mg/kg" — the
test stopped before the animals died. Those are not measurements of the same
kind and averaging them in would quietly corrupt the scale. I dropped them.

What is left: 8,759 records on 6,775 chemicals. 902 chemicals carry repeats.

### The number

```
pooled within-chemical sd  =  0.322 log units   (per single measurement)
median per-chemical sd     =  0.150
90th percentile range      =  0.859
```

Two labs measuring the same chemical disagree by about a third of a log unit.
That is the floor. Note that 5,873 of the 6,775 chemicals have exactly one
record, so most labels carry the full 0.322 — averaging buys nothing when
there is nothing to average.

### What the floor implies

A perfect model — one that predicts the true LD50 exactly — still shows error,
because the label it gets scored against is wrong by 0.322. For normally
distributed error the mean absolute deviation is sd × √(2/π):

```
irreducible MAE  ~=  0.24 - 0.26 log units
```

No model on this endpoint can score better than roughly 0.25 MAE. Not with
better features, not with a bigger network, not ever. Published models on this
data land around 0.45-0.60. So real headroom exists — but less than half the
distance looks available, and the closer a model gets to 0.25 the smaller any
feature improvement can possibly be.

That is exactly why the minimum detectable effect has to come next.

---

## Next

Step 5 computes the minimum detectable effect, with a null calibration: I run
the comparison once with the real features and once with the same features
shuffled. Shuffled features carry no information, so any "improvement" they
show is pure noise — and the spread of that noise IS the detection floor.
It doubles as a leak test. If shuffled features help, the pipeline is broken.

---

## Step 5 — Building one table to test on

Script: `05_build_matrix.py` → `matrix/modeling_matrix.csv`, `reports/05_matrix.txt`

13,328 molecules from LDToxDB with a rat oral LD50. For each one: 214 RDKit
descriptors (the baseline any competent modeller would use), your six
predicted properties, each property's applicability-domain score, and a
structural cluster.

Clustering used sphere exclusion at Tanimoto ≥ 0.35 — the same cutoff your own
notes use. 3,577 clusters for 13,328 molecules. Clusters do two jobs. Folds
split on them, or PFOA trains while PFNA tests and the score is a fiction. And
the bootstrap resamples them, or a homologous series counts as twenty
independent pieces of evidence when it is one.

Computing fingerprints and descriptors once and reusing them is the difference
between a minute and an hour. But reuse drifts from your prediction code, so
the script checks itself: 48 spot comparisons against your own
`predict_with_confidence`, all agreeing to 1e-3, and it aborts if any disagree.

### The finding that reframes everything

```
in domain, out of 13,328 molecules
  dipole_moment          285     (2.1%)
  homo_lumo_gap          268     (2.0%)
  oxidation_potential    458     (3.4%)
  reduction_potential    535     (4.0%)
  logKow                 852     (6.4%)
  logKaw                 676     (5.1%)
  all six at once        221     (1.7%)
fluorinated molecules    842     (6.3%)
```

Your property models are trained on PFAS. LDToxDB is mostly pharmaceuticals
and agrochemicals. So for 94% or more of this dataset, your features are
extrapolations — the model answers, but the answer is a guess outside the
chemistry it learned.

Also: 252 molecules are cations, a charge class none of these models ever saw.
Their charge block silently becomes all zeros. Your own code comments warn
about exactly this. It is happening here.

---

## Step 6 — The minimum detectable effect, with a null control

Script: `06_mde.py` → `reports/06_mde.txt`, `mde/per_molecule_*.csv`

Three models, same molecules, same folds, same five seeds:

- **baseline** — 214 descriptors
- **treatment** — baseline + your six properties
- **null** — baseline + those same six columns, shuffled between molecules

Shuffled columns carry no information. So the spread of the null-versus-
baseline difference measures the detection floor directly, with no formula to
misapply. Four evaluation sets, 75 fits each, about five minutes total.

**A correction to my own method.** I first read the null arm as a leak test and
flagged it when it moved at all. That was wrong. Adding six worthless columns
to a tree model makes it slightly *worse* — the trees waste splits on them.
That is dilution, and it is expected. Only a null arm that *improves* on
baseline indicates a leak. The verdict lines inside `reports/06_mde.txt` are
miscalibrated for this reason. Step 7 supersedes them.

---

## Step 7 — The three contrasts, separated

Script: `07_contrasts.py` → `reports/07_contrasts.txt`, `mde/contrasts.csv`

Because dilution is real, "baseline + six real columns versus baseline" mixes
two effects. The null arm separates them:

```
null  - baseline   =  the price of six extra columns       (dilution)
treat - null       =  the information your columns carry   (the real question)
treat - baseline   =  both at once                         (what step 6 reported)
```

The middle line is the answer. Nothing was refitted — this reuses the
per-molecule errors step 6 already saved.

### Results

| set | n | clusters | baseline MAE | MDE | information effect | 95% CI | P |
|---|---|---|---|---|---|---|---|
| all molecules | 13,328 | 3,577 | 0.4504 | 0.0020 | **−0.0025** | [−0.0040, −0.0011] | 1.000 |
| fluorinated | 842 | 345 | 0.5693 | 0.0149 | +0.0077 | [−0.0027, +0.0179] | 0.076 |
| in domain, all six | 221 | 75 | 0.4973 | 0.0264 | −0.0023 | [−0.0232, +0.0132] | 0.627 |
| in domain, partition | 628 | 224 | 0.4264 | 0.0108 | **−0.0109** | [−0.0186, −0.0035] | 0.998 |

Negative means your features beat their own shuffled copies. The leak test
passed on all four sets.

### Reading it

**The experiment was not underpowered.** This is the headline, and it
contradicts what I expected going in. Three of the four sets detect changes of
0.4% to 2.6% of baseline MAE. Only the 221-molecule set is genuinely blind, at
5.3%. So the murky results you have been getting are not mostly a power
problem. The effects really are small.

**Your features do carry information.** On the in-domain partition set the
effect is −0.0109 with a confidence interval that excludes zero and P = 0.998.
That is a real signal, found with a proper null control and cluster-level
inference. It is not noise.

**The information is small against what is available.** Baseline MAE on that
set is 0.4264 and the label floor is 0.2430, leaving 0.1834 of reachable
headroom. Your features recover 0.0109 of it — about **6% of the achievable
improvement**. Real, and far too small to carry a platform or anchor a paper.

**The pattern across the four sets is coherent, and it is the domain story.**
Signal appears where the property models are in domain. It vanishes when
domain is ignored. It washes out to near nothing when averaged over 13,000
mostly irrelevant molecules. That is applicability-domain gating, measured
cleanly for the first time.

**The fluorinated set is the instructive failure.** That is where the features
should shine, and instead they do marginally worse than shuffled. The reason
is a definition error: `has_F` is not the same as "PFAS". LDToxDB's fluorinated
molecules are largely pharmaceuticals carrying one fluorine, which your
PFAS-trained models have no business predicting. Only a fraction of those 842
are in domain. Selecting on fluorine rather than on domain is the mistake, and
it is probably a mistake worth checking for elsewhere in this project.

**Dilution has a practical consequence.** Bolting six columns on costs +0.003
to +0.008 MAE. On the best set the information (−0.0109) only just beats the
cost (+0.0059), so the net against a plain baseline is −0.0049 with a
confidence interval of [−0.0107, +0.0005] — straddling zero. Naively adding
these features is roughly break-even. You win only by gating on domain first,
and then only slightly.

---

## Where this leaves the project

Two measured facts now sit side by side.

**The BDE model is strong.** 91.7% correct on which bond is weakest, out of
sample. 4.5 times better than looking up the bond type. When it errs it names
a bond half a kcal/mol from the true weakest, which is chemically the same
answer.

**The six scalar properties are weak as toxicity features.** Real information,
about 6% of available headroom, and only inside a domain covering 2–6% of the
molecules that have labels.

Those two facts point the same way. Your reactivity descriptors pay off where
the endpoint is itself a reaction. Mammalian LD50 is not one — it is dominated
by whole-molecule behaviour that 214 cheap descriptors already capture, which
is why the baseline sits where it does and why six more columns move it so
little.

### What I would do next, in order

1. **Test the BDE features.** They have never been tried as toxicity inputs,
   and they come from your strongest model. Per-molecule summaries — weakest
   C–F, weakest overall, spread — are cheap to compute from the fragmentation
   code already in `predict.py`. This is the one remaining chance for the
   toxicity route, and it deserves a fair test.

2. **Fix the evaluation set.** Replace `has_F` with a real PFAS definition.
   `pfas8k-classified.csv` has 7,882 PFAS structures; intersect it with the
   labels and test on that, gated by domain.

3. **Move to a reaction endpoint.** Defluorination extent, reductive
   defluorination, electrochemical or UV-sulfite destruction. BDE is
   mechanistically central there rather than incidental, so the expected
   effect is large enough to clear a detection floor comfortably.

4. **Only then consider more DFT.** The ceiling test logic in
   `00_minimum_detectable_effect.md` still applies, and nothing measured so
   far says precision is the bottleneck. On this endpoint, relevance is.

### One bug to fix regardless

`predict.py` defaults to `model_dir='ML_Models'`, which from the project root
loads the August BDE model (holdout MAE 1.357) instead of the October one
(1.065). One line.

---

## Step 8 — Chain length, and the thing it uncovered

Script: `08_chain_length.py` → `reports/08_chain_length.txt`, `matrix/chain_length.csv`

Chain length drives PFAS toxicity. That raised three worries about steps 6–7.
I measured all three. Two cleared. The third turned into something worse.

First, a better definition. `has_F` is not PFAS. The OECD 2021 definition asks
for at least one fully fluorinated methyl or methylene carbon — a real CF3 or
CF2 with no hydrogen and no other halogen. I implemented it and also computed
the longest connected run of perfluorinated carbons, which is the chain length
that matters.

```
has_F  (what steps 6-7 used)          842
PFAS by OECD 2021                     472
has_F but NOT PFAS                    370
longest perfluoro chain >= 4           24
```

### Worry 1 — was the baseline just molecular size? No.

| set | size + chain (7 cols) | all 214 descriptors | + your 6 DFT |
|---|---|---|---|
| PFAS (OECD) | 0.6793 | 0.5223 | 0.5254 |
| PFAS in partition domain | 0.6278 | 0.4411 | 0.4445 |
| in partition domain | 0.5665 | 0.4272 | 0.4222 |

Size and chain length alone score 0.57–0.68. The full descriptor set scores
0.43–0.52. So the baseline is doing considerably more than counting atoms, and
your features are not merely competing against a size proxy. Worry cleared.

*A bug in my own script:* the line printing "size explains N% of what the full
baseline achieves" returns values above 100% because the formula breaks when
the size-only MAE exceeds the full MAE. Ignore that line. The table above is
the honest comparison.

### Worry 2 — did the domain filter truncate chain length? No. The opposite.

```
PFAS, chain 1-3    n=448    in partition domain  275  (61.4%)
PFAS, chain 4-6    n= 13    in partition domain   13  (100%)
PFAS, chain 7-9    n= 11    in partition domain   11  (100%)
```

The filter keeps **every** long-chain molecule and discards only short ones.
Your DFT training set covers the long chains well. Worry cleared, and it is
a point in favour of your models.

### Worry 3 — do clusters swallow homologous series? Barely.

```
PFAS clusters with >=3 members                48
chain-length spread within them: median 0, mean 0.4, max 8
clusters spanning >=3 chain lengths            2
```

Only two clusters span a real homologous series. My Tanimoto 0.35 grouping was
not destroying the chain-length signal. Worry largely cleared — though for the
reason below, not because the splitting was clever.

### What actually came out of this

**The LD50 dataset contains almost no long-chain PFAS.**

Of 13,328 molecules with a rat oral LD50, exactly **24** carry a perfluoro
chain of 4 or more carbons. Thirteen sit at chain 4–6, eleven at 7–9.

The 448 "PFAS" at chain 1–3 are overwhelmingly pharmaceuticals and
agrochemicals wearing a single CF3. They satisfy OECD on a technicality. They
are not what your platform screens for.

So chain length cannot drive anything in this dataset, because the dataset has
no chain-length range. Spearman(y, chain) is −0.189, and the mean label barely
moves across the bands — 3.078, 2.156, 2.955. Those middle and upper numbers
rest on 13 and 11 molecules.

This changes the verdict on the whole LD50 route. Steps 6–7 concluded the
effect was real but small. Step 8 says something stronger and simpler:

> **The molecules of interest are not in this dataset.** No feature set, no
> amount of statistical power, and no cleverer split can fix that. PFOA, PFOS,
> PFNA, PFBS, the short-chain replacements — the compounds a screening
> platform exists to rank — number two dozen here.

Your question about chain length is what exposed this. Had we moved straight on
to BDE features, we would have tested them on 24 relevant molecules inside a
sea of trifluoromethyl drugs, got another murky answer, and gone round again.

### Consequence for the next step

Testing BDE features on this endpoint is no longer worth doing. The limit is
not the features; it is that the endpoint has no PFAS in it.

What is needed is an endpoint where PFAS actually carry measurements and where
chain length genuinely varies:

- **Reductive defluorination** (UV-sulfite, electrochemical) — datasets of
  perfluoroalkyl acids across C4–C10 with measured defluorination extent, and
  BDE is mechanistically the governing quantity.
- **Oxidative destruction / mineralisation** — same chemistry, same chain
  range.
- **Sorption and treatability** — GAC, ion exchange, membrane rejection across
  the chain series, where logKow and logKaw are mechanistically central rather
  than incidental.

Each has what LD50 lacks: the right molecules, across the right chain lengths,
with properties that your descriptors govern rather than decorate.

---

## Step 9 — Correcting step 8, and finding the real asymmetry

Script: `09_strata.py` → `reports/09_strata.txt`

**Step 8 was framed wrong and its conclusion does not stand.** I treated "PFAS"
as long-chain perfluoroalkyl, found 24 such molecules, and declared the
endpoint empty of anything relevant. But a PFAS replacement is *designed* to be
less fluorinated — often a single CF3, sometimes one fluorine. A platform that
screens PFAS and their replacements has to work across the whole fluorination
range. Those 448 lightly fluorinated molecules I dismissed are the replacement
space, not noise.

### Everything, by fluorine count

| stratum | n | clusters | y mean | y sd | in partition domain | in all six |
|---|---|---|---|---|---|---|
| no F | 12,486 | 3,403 | 2.382 | 0.861 | 2.0% | 0.0% |
| 1 F | 262 | 150 | 2.670 | 0.882 | 17.6% | 9.2% |
| 2–3 F | 424 | 170 | 2.945 | 1.070 | 55.2% | 31.8% |
| 4–6 F | 111 | 62 | 3.008 | 1.317 | 55.0% | 34.2% |
| 7–12 F | 28 | 22 | 2.695 | 1.010 | 67.9% | 42.9% |
| 13+ F | 17 | 6 | 2.621 | 0.635 | 100.0% | 70.6% |

### The screening space, split by the platform's two jobs

```
fluorinated molecules with a label        842    (345 clusters)
  replacement-like (chain 0-3)            818    (338 clusters)  y sd 1.060
  legacy-like      (chain 4+)              24    (  9 clusters)  y sd 0.572
```

### The asymmetry that actually matters

Read the domain column down the table. Coverage **rises** with fluorination:
17.6% at one fluorine, 55% in the middle, 100% at thirteen or more.

Your property models cover the heavily fluorinated end beautifully and the
lightly fluorinated end badly. Label availability runs the opposite way — 262
molecules at one fluorine, 17 at thirteen or more.

> **Where the data is, your models are out of domain. Where your models are in
> domain, there is almost no data.**

That is the single most useful sentence to come out of this folder. It is not a
wrong-endpoint problem and it is not a power problem. It is an anti-correlation
between label coverage and model coverage.

### Two consequences

**1. The set D signal stands, and I under-sold it.** −0.0109 MAE against
shuffled features, CI [−0.0186, −0.0035], P = 0.998. I discounted it as a
narrow slice. It is not — it sits squarely in the replacement-like space the
platform must screen. The result is on target.

**2. The legacy end cannot be measured on this endpoint.** Nine clusters.
MDE scales as 1/√clusters, so its floor is √(338/9) ≈ **6.1× wider** than the
replacement end's. Any pooled number is set almost entirely by the replacement
side — the legacy side is 2.9% of the fluorinated set and 0.18% of everything,
so it could be arbitrarily bad without moving a headline MAE. **Every number
from here on gets reported stratified.**

### What this does to "do we need more DFT data?"

It gives that question its first defensible answer in this project. The ceiling
test in `00_minimum_detectable_effect.md` asks whether the bottleneck is
relevance or precision. For the replacement half it is neither — it is
**coverage**. Your property models were trained on PFAS, so they extrapolate on
single-fluorine organics, which is exactly where the labels live.

So the DFT target is not more perfluoroalkyl chains. It is lightly fluorinated
chemical space: one or two fluorines on otherwise ordinary organic scaffolds.
That extends the domain to cover 82% of the single-F molecules currently
outside it.

### Revised next steps

1. **BDE features, stratified.** Back on the table — step 8's dismissal rested
   on the wrong framing. Train broad, evaluate on the fluorinated set, report
   replacement-like and legacy-like separately, with the null arm.
2. **Decide the training scope.** Train on all 13,328 and evaluate on the 842,
   or train only on fluorinated molecules? Broad training usually wins when the
   target subset is small, but it is a design choice, not a given.
3. **Then the coverage question.** If BDE features also fall short on the
   replacement end, the asymmetry above says why, and extending DFT into
   lightly fluorinated space becomes the justified next spend.
