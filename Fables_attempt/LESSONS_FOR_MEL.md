# Lessons: how to tell whether a feature actually helps

Written to be read cold, by someone who has not followed this project. No
prior statistics needed. Everything here is a tool you can carry to any
modelling question, not just PFAS.

---

## Lesson 1 — A difference is not an effect

You build a model. It scores a mean absolute error of 0.4264.

You add six new features. Now it scores 0.4215.

Better by 0.0049. Did the features help?

You cannot tell yet, and this is the trap nearly everyone falls into. That
0.0049 is not the effect of your features. It is:

```
observed difference  =  true effect  +  noise
```

Change the random seed, shuffle which molecules land in which fold, and the
number moves. Maybe to 0.0070. Maybe to −0.0020. Until you know how much it
moves *on its own*, a difference of 0.0049 means nothing.

So the first job is never "measure the effect." It is "measure the noise."

---

## Lesson 2 — Pairing kills most of the noise

The naive approach scores model A, scores model B, subtracts. That throws away
an enormous amount of precision.

Instead, score both models on **the same molecules, the same folds, the same
seeds**. Then for each molecule, subtract its two absolute errors:

```
molecule 1:  A errs by 0.31,  B errs by 0.28   ->  difference  -0.03
molecule 2:  A errs by 1.84,  B errs by 1.79   ->  difference  -0.05
molecule 3:  A errs by 0.07,  B errs by 0.12   ->  difference  +0.05
```

Why this helps so much: both models inherit the **same wrong label**. Both
stumble on the **same weird molecules**. Molecule 2 is hard for everyone — and
notice that its huge error mostly cancels in the difference column.

Those shared difficulties vanish when you subtract. The spread of the
difference column is far smaller than the spread of either error column.
Pairing is the only reason detecting a 1% improvement is even thinkable.

**Rule: never compare two models on different splits.**

---

## Lesson 3 — Count your evidence honestly

Now turn that difference column into an error bar. The standard way is the
bootstrap: resample your data with replacement a few thousand times, recompute
the mean each time, and look at how much it jumps around.

But resample **what**?

Here is the trap. PFOA and PFNA differ by one CF₂ group. They are different
molecules with different toxicities — that part is real. But their *errors are
correlated*: if the model has the whole perfluorocarboxylate family pitched
too low, it is wrong on every member at once.

So they are not two independent pieces of evidence. Resampling molecules would
pretend you have 628 independent facts when you have perhaps 224.

The fix is to group structurally similar molecules into **clusters** and
resample clusters. Same for the train/test split: hold out whole clusters, or
PFOA trains while PFNA tests and you have tested nothing except interpolation.

**Rule: resample and split on the unit of independence, not the unit of
measurement.**

### The honest caveat

Clustering has a cost, and it is easy to overdo. Cluster too aggressively and
you may group away the very variation your features exist to explain. If chain
length is the signal, and you cluster by structural similarity, chain-length
clusters disappear into each other and the task becomes artificially
impossible.

The cutoff is a real choice with real consequences. Do not inherit a number
from elsewhere in the project because it looks familiar — check whether the
answer moves when you change it. If the measured effect grows as clustering
loosens, your cutoff was eating the signal.

---

## Lesson 4 — The minimum detectable effect

Put lessons 2 and 3 together and you get a standard error: how much your
paired mean difference wobbles from chance alone.

Then:

```
MDE  =  2.8  x  SE
```

The 2.8 is 1.96 + 0.84 — the two-sided 5% threshold plus 80% power. In plain
words: **an effect at least this big gets caught four times out of five. An
effect smaller than this, you cannot reliably distinguish from noise.**

Worked example from this project:

```
628 molecules, 224 clusters
cluster bootstrap SE          0.0039
MDE  =  2.8 x 0.0039       =  0.0108 MAE units
baseline MAE                  0.4264
so the floor is 2.5% of baseline
```

That set could reliably see a 2.5% improvement. Not much less.

### Why this must come first

Compute the MDE **before** running the real comparison, because it tells you
whether the experiment can answer the question at all.

And here is the reason it matters so much:

> **A null result from an underpowered experiment is uninformative, not
> negative.**

Without the MDE you cannot separate these two situations:

- the features genuinely do not help
- the features help, but your setup cannot see it

Both print *"no significant improvement."* Months disappear into that
ambiguity. The MDE is what dissolves it.

---

## Lesson 5 — The null arm, and why you cannot skip it

Build a third model. Take your six new feature columns and **shuffle them
between molecules** — molecule 1 gets molecule 847's values, and so on.

Shuffled columns carry zero information, by construction. So this "null" model
should be no better than the baseline.

Run it on the same folds and seeds. It does three jobs.

### Job 1 — a yardstick made of pure noise

You could get your SE from the treatment-versus-baseline differences. But that
spread is contaminated: if the features really help some molecules a lot and
others not at all, that genuine variation inflates the SD and your floor comes
out too high.

The null arm has no real effect in it. Its spread is noise and nothing else.
That is a clean floor.

### Job 2 — separating information from the price of carrying columns

This is the subtle one, and in this project it changed the answer.

A gradient-boosted tree with six extra columns spends some of its splits on
them. If the columns are worthless, those splits are wasted, and the model gets
slightly **worse**. Call it dilution.

So with three arms you can finally pull the two effects apart:

```
null  - baseline   =  the price of six extra columns      (dilution cost)
treat - null       =  what your columns actually know     (THE REAL QUESTION)
treat - baseline   =  both at once, tangled together
```

With only two arms you see the third line and nothing else. And then you cannot
tell *"my features carry nothing"* from *"my features carry something and the
dilution cost ate it."* Those two call for completely different next moves.

Real numbers from this project:

```
baseline                 0.4264
treatment                0.4215
null                     0.4323

dilution cost  (null - baseline)    +0.0059
information    (treat - null)       -0.0109   <-- CI [-0.0186, -0.0035]
both           (treat - baseline)   -0.0049   <-- CI [-0.0107, +0.0005]
```

Read the bottom line alone and you would say "nothing happening, interval
crosses zero." Read the middle line and the features clearly carry real
information — the interval is clear of zero. The dilution cost was hiding it.

### Job 3 — a free leak test

If the **shuffled** features *improve* the model, something leaks: information
is reaching the model through a path it should not have. Then every other
number you have computed is worthless.

This costs you nothing and it has caught real bugs. Always look.

**Rule: three arms, always. Baseline, treatment, and treatment-with-shuffled-
features.**

---

## Lesson 6 — Know the floor you can never cross

Separate from all of the above: some error is in the *labels*, not the model.

If two labs measure the same chemical and disagree, a perfect model still
scores badly, because the number it is graded against is wrong.

You can measure this whenever your data has repeat measurements. In this
project, 902 chemicals had repeats:

```
within-chemical sd       0.322 log units
irreducible MAE  =  sd x sqrt(2/pi)  =  ~0.243
```

So no model on rat oral LD50 ever scores better than about 0.243, with any
features, any architecture, ever.

That reframes every result. A baseline at 0.4264 against a floor of 0.2430
leaves 0.1834 of reachable headroom. Features that win 0.0109 of it have
recovered about **6% of what was available** — real, and far too small to
build on.

Without the floor, 0.0109 is just a number. With it, you know what it is worth.

---

## The checklist

1. Measure label noise first. It sets the scale for everything.
2. Pair every comparison: same molecules, same folds, same seeds.
3. Cluster, and split and resample on clusters — then check that your cutoff
   isn't eating the signal.
4. Compute the MDE before the real run. Decide then whether to run it.
5. Always include a shuffled-feature null arm.
6. Report the information contrast (treat − null), not just treat − baseline.
7. Judge any effect against both the MDE and the available headroom.
