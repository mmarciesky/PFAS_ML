# Independent review — `Fables_attempt`

Reviewer: independent agent, 2026-11-25. Nothing in the existing folder was modified.
All new code lives in `audit/`:

- `audit/A1_dupes_and_clusters.py` → `audit/A1_out.txt`
- `audit/A2_fingerprint_control.py` → `audit/A2_out.txt`, `audit/A2_contrasts.csv`

Both were run with `C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe`.

---

# Part 1 — Audit

## 1.0 What holds up

Say this first, because most of what follows is criticism and it would be unfair
to leave the impression the folder is sloppy. It is not. Specifically:

- **The pipeline is reproducible.** `A2` re-ran the baseline / treatment / null
  arms from scratch and reproduced `reports/07_contrasts.txt` to four decimals
  on every set (set D: 0.4264 / 0.4215 / 0.4323; information effect −0.0109,
  CI [−0.0186, −0.0035], P 0.998). That is a better reproducibility record
  than most published work.
- **`MDE = 2.8 × SE` is the correct constant.** z(0.975) + z(0.80) = 1.960 +
  0.8416 = 2.8016. It is the minimum detectable effect at 80 % power, two-sided
  α = 0.05. No complaint.
- **The paired difference of absolute errors is the right statistic.**
  mean(ae_treat) − mean(ae_null) is identical to the difference in MAE, and
  pairing on fixed folds is the variance-minimising way to do it.
- **The cluster bootstrap in `07_contrasts.py` is implemented correctly.**
  `sums[pick].sum() / sizes[pick].sum()` is the size-weighted ratio estimator,
  which agrees with the point estimate `delta.mean()` inside each resample.
  Resampling clusters rather than molecules is the right choice. (`flat` and
  `offs` are dead code — harmless.)
- **The step-6 → step-7 correction was the right call.** Recognising that
  adding six worthless columns costs a tree model something, and that only an
  *improving* null arm indicates a leak, is a genuine methodological catch.
- **The BDE audit (step 2) is the strongest thing in the folder** and the
  top-1-weakest-bond framing (91.7 % / 90.1 %) is the correct way to score a
  model whose job is to rank bonds.

## 1.1 THE MISSING CONTROL — and it kills the headline result

This is the main finding of the review.

The six "DFT features" are **predictions from structure**. The property models
take a Morgan fingerprint plus RDKit descriptors and emit a number. The
baseline block in `05_build_matrix.py` is **RDKit descriptors only — no
fingerprint**. So any gain the six columns show over that baseline has two
possible sources:

1. DFT physics that the property models learned, or
2. plain structural information from the fingerprint, re-encoded through a
   regression and handed to XGBoost as six dense columns.

**The shuffled null cannot tell these apart.** Permuting destroys both at once.
So `treat − null` answers "do these columns carry *any* information?", not "do
these columns carry *DFT* information?" — but the lab notebook reads the result
as the latter ("Your features do carry information… That is applicability-domain
gating, measured cleanly for the first time").

`audit/A2_fingerprint_control.py` adds the missing arm: **six principal
components of the same Morgan fingerprint** (`fpc6`). Same column count, same
"derived from structure" status, zero DFT content. Three contrasts become
available:

```
treat - null   = information of ANY kind            (what step 07 measured)
fpc6  - null   = how much 6 cheap structural numbers reproduce
treat - fpc6   = information SPECIFIC to the DFT models
```

Results (5 folds × 5 seeds, same hyperparameters, same permutation seed 12345,
20 000-replicate cluster bootstrap):

| set | n | clus | %F | base | +DFT | +shuf | +fpc6 | treat−null | treat−fpc6 | treat−base (deployable) |
|---|---|---|---|---|---|---|---|---|---|---|
| B_fluorinated | 842 | 345 | 100 | 0.5693 | 0.5744 | 0.5666 | 0.5692 | **+0.0077** | +0.0052 | +0.0051 |
| C_indomain_all_six | 221 | 75 | 100 | 0.4973 | 0.5026 | 0.5049 | 0.4971 | −0.0023 | +0.0055 | +0.0053 |
| D_indomain_partition | 628 | 224 | **60** | 0.4264 | 0.4215 | 0.4323 | 0.4300 | **−0.0109** | **−0.0086** | −0.0049 |
| **E = D ∩ fluorinated** | **377** | **133** | **100** | 0.4787 | 0.4874 | 0.4910 | 0.4839 | **−0.0036** | **+0.0036** | **+0.0087** |

Full CIs in `audit/A2_out.txt`. Two things fall out.

**(a) On set D the signal does survive the tougher control.**
`treat − fpc6` = −0.0086, CI [−0.0161, −0.0010], P(helps) = 0.987. So on set D
the DFT columns beat six fingerprint PCs, not just their own shuffled copies.
Credit where due — I expected this to collapse and it did not.

**(b) But set D is not the set the lab notebook says it is, and on the set it
*claims* to be, everything collapses.**

Step 9 writes:

> "**1. The set D signal stands, and I under-sold it.** −0.0109 MAE against
> shuffled features… I discounted it as a narrow slice. It is not — it sits
> squarely in the replacement-like space the platform must screen. The result
> is on target."

**Set D is 40 % non-fluorinated.** 251 of its 628 molecules contain no fluorine
at all (`audit/A1_out.txt`). They are ordinary organics that happen to clear a
top-5-Tanimoto threshold against a PFAS training set. The arithmetic was
already visible in the folder's own reports and was not done: `reports/05` says
2.0 % of the 12,486 no-F molecules are in partition domain (≈250), and
`reports/09` says 377 fluorinated molecules are in partition domain —
250 + 377 = 627 ≈ 628.

Set E restricts set D to the fluorinated molecules — the actual screening
space. The result:

- `treat − null` falls from −0.0109 to **−0.0036**, CI [−0.0153, +0.0086],
  P(helps) 0.732 → **no signal**.
- `treat − fpc6` **flips sign** to +0.0036 → the DFT features now do *worse*
  than six fingerprint PCs.
- `treat − baseline`, the only comparison that describes what you would
  actually deploy, is **+0.0087, CI [+0.0001, +0.0167]** → adding the six
  features makes the model **significantly worse** on the fluorinated,
  in-domain set.

Set E has 133 clusters against D's 224, so its floor is wider (MDE 0.0169 vs
0.0108) and some of the loss of significance is power. But power does not
explain a 3× drop in the point estimate *and* a sign flip on `treat − fpc6`.
The honest reading is that the set D effect is carried by the non-fluorinated
251, and **there is no measured evidence that these six features help on
fluorinated molecules — on any set, by any contrast.**

Set B (842 fluorinated, 345 clusters — *more* clusters than D) agrees: +0.0077,
features worse than shuffled.

> **Verdict: step 9's conclusion 1 is wrong, and it is the conclusion the lab
> notebook calls "the result is on target." The "set D signal" is not a
> PFAS-replacement result. Every fluorinated evaluation set — B (345 clusters),
> C (75), E (133) — shows no benefit or a penalty.**

Step 7's attribution of the pattern to applicability-domain gating does not
survive either. Set C is the *strictest* domain filter and is 100 % fluorinated
— if domain gating were the mechanism, C should show the largest effect. It
shows −0.0023, P = 0.627, and `treat − fpc6` = +0.0055. "The pattern across the
four sets is coherent, and it is the domain story" is not supported; the sets
that are both in-domain and fluorinated are the ones that show nothing.

## 1.2 Statistical issues

### 1.2.1 The null arm is a single permutation — this is a real defect

`06_mde.py` line:

```python
rng = np.random.default_rng(12345)
perm = rng.permutation(len(sub))            # the null: break the pairing
Xn = Xd[perm]
```

One draw. The entire detection floor, the dilution estimate and the information
contrast all rest on it. A permutation test needs many draws; with one, the
`treat − null` difference carries that permutation's idiosyncratic noise, and
the cluster bootstrap does not capture it (it resamples molecules, not shuffles).

The folder's own numbers show this is not hypothetical. The "dilution cost" —
which the notebook describes as a property of adding six columns — comes out
+0.0032 (A), **−0.0026 (B)**, +0.0076 (C), +0.0059 (D). A real cost of carrying
six extra columns cannot be negative. The spread across sets, and the sign flip
on B, are permutation noise being read as structure. The sentence "Bolting six
columns on costs +0.003 to +0.008 MAE" over-interprets four noisy draws.

**Fix:** 10–20 independent permutations, average the null arm's per-molecule
errors across them, and report the between-permutation spread. Cost: 10–20×
the null arm only. Until that is done, every `treat − null` number has an
unquantified extra variance component and the MDEs are optimistic.

Note that one choice here was *good*: permuting the whole six-column block as a
unit preserves the joint distribution of the six properties. Keep that.

### 1.2.2 `P` is not a p-value

`p_help = float((b < 0).mean())` is the bootstrap mass below zero. It is
reported in the tables under the heading `P`, and the lab notebook writes
"P = 0.998" and "P = 1.000" alongside "the confidence interval excludes zero."
A reader will take those as p-values, which they are not — they are
approximately *one minus* a one-sided p-value. Rename the column
`P(beats shuffled)` everywhere, or report `1 − p_help`. This is presentation,
not arithmetic, but in a paper it would draw a referee's blood.

### 1.2.3 No multiplicity correction, and the "signal" sits exactly on its own floor

Four evaluation sets × three contrasts = 12 tests, no correction, and the sets
are nested (C ⊂ D, everything ⊂ A), so they are not independent replications.
The one set that clears its floor does so by 1 %: effect −0.0109 against
MDE 0.0108. That is the signature of winner's-curse selection among several
looks at overlapping data. Set E then fails to replicate it — which is what you
would expect from a selection artefact.

### 1.2.4 The inference is conditional on one fold assignment

`GroupKFold` is deterministic (no shuffle), so the five seeds vary only
XGBoost's internal subsampling, not the split. The bootstrap therefore
quantifies molecule-sampling variability at a *fixed design*. That is a
defensible target and the pairing argument is sound, but it should be stated,
and repeated-CV with several cluster-assignment seeds would be cheap insurance.

### 1.2.5 Step 6's leak test is circular (acknowledged, but worth stating plainly)

`leak = abs(d_null.mean()) < mde` with `mde = 2.8 * se_null` tests the null arm
against its own standard error. The notebook says step 6's verdicts are
superseded; it should say *why* — this line cannot fail for reasons unrelated
to the quantity it is built from. Step 7's version (`c_dilute["ci_hi"] < 0`) is
correct.

### 1.2.6 Headroom arithmetic mixes two reference points

Step 7 computes headroom as `baseline MAE − label floor` = 0.4264 − 0.2430 =
0.1834, then says the features "recover 0.0109 of it — about 6 % of the
achievable improvement." But −0.0109 is measured **against the shuffled null**,
not against the baseline. The baseline-referenced effect is −0.0049, i.e.
**2.7 %** of headroom, with a CI straddling zero. Both numbers are in the
folder; the one quoted in the summary is the flattering one. (On set E the
baseline-referenced effect is +0.0087 — negative headroom.)

## 1.3 Leakage

### 1.3.1 Same molecule under different SMILES — real, but mostly contained

`05_build_matrix.py` deduplicates on canonical SMILES only: no salt stripping,
no neutralisation, no tautomer canonicalisation, no stereo flattening.
Measured (`audit/A1_out.txt`, 13,328 rows):

| key | distinct | duplicate groups | redundant rows |
|---|---|---|---|
| full InChIKey | 13,328 | 0 | 0 |
| InChIKey skeleton (stereo/protonation-blind) | 12,196 | 1,018 | 1,132 |
| desalted + neutralised, flat SMILES | 12,236 | 980 | 1,092 |
| desalted + neutral + tautomer skeleton | 11,977 | 1,191 | 1,351 |

So **~8 % of the matrix is stereoisomer / tautomer redundancy.** Good news:
zero multi-fragment (salt) SMILES, so LDToxDB is already desalted, and of the
980 flat-duplicate groups only **12 are split across clusters** — the
fingerprint clustering catches almost all of them. Within-group label spread is
median 0.000, mean 0.086, so most are the same measurement entered twice.

**Impact: small.** But (a) it inflates the nominal n by ~1,100, (b) 58
duplicate groups contain a fluorinated molecule, which matters more on an 842-
molecule set, and (c) the notebook never mentions this check. Add an
InChIKey-skeleton dedup before the next run.

### 1.3.2 Sphere-exclusion clustering does not do what the notebook claims

The notebook: *"Folds split on them, or PFOA trains while PFNA tests and the
score is a fiction."* Leader-based sphere exclusion is **not transitive** —
each molecule joins its nearest leader, so two mutually similar molecules can
land in different clusters if each is nearer a different leader. Measured
(2,500-molecule random sample, max Tanimoto to any molecule in a *different*
cluster):

| threshold | share of molecules with a cross-cluster neighbour |
|---|---|
| ≥ 0.9 | 1.2 % |
| ≥ 0.8 | 3.3 % |
| ≥ 0.7 | **9.8 %** |
| ≥ 0.6 | 24.2 % |
| ≥ 0.5 | 45.7 % |

Median max cross-cluster Tanimoto is **0.475 — above the 0.35 cutoff used to
*define* a cluster.** Fluorinated subset (all 842) is the same: 8.9 % have a
cross-cluster neighbour at ≥ 0.7.

Two consequences:

1. **Absolute MAEs are optimistic.** ~10 % of test molecules have a near-twin
   in training. Baseline MAE 0.4504 is not a clean scaffold-split number, and
   the comparison with "published models land around 0.45–0.60" is
   apples-to-oranges in the folder's favour.
2. **3,577 clusters overstates the number of independent units**, so the
   bootstrap SEs — and therefore every MDE — are too small. The
   1/√clusters scaling in step 9 inherits this.

The paired contrast (`treat − null`) is largely immune, because the same
leakage sits in all three arms. So this does not rescue the feature question;
it means the error *levels* and the power claims are soft.

Also: the 0.35 cutoff is justified in a comment as *"matches the in-domain
cutoff used in your notes."* A domain-similarity threshold and a
cluster-splitting threshold answer different questions and there is no reason
they should be the same number. Pick the cluster cutoff on its own merits
(0.5–0.6 Butina, or Murcko-scaffold grouping, and then check cross-cluster
similarity the way `A1` does).

### 1.3.3 Cations

252 molecules carry positive formal charge (228 at +1, 22 at +2, 2 at +3) —
a class the property models never saw, whose charge block goes to zeros. The
notebook flags this correctly. Worth adding: it barely touches the sets that
matter — 4 cations in set B, **0 in set C, 4 in set D**. So it is a data-hygiene
note, not an explanation for anything.

## 1.4 The label-noise estimate

**The derivation is right.** For a label y = y_true + ε with ε ~ N(0, σ), a
perfect model shows E|error| = σ√(2/π) = 0.7979σ. 0.322 × 0.7979 = 0.257 for a
single-record label; the script's 0.243 is the same quantity averaged over the
replicate counts in the aggregated file. The notebook's "0.24–0.26" range is
honest and the two numbers differ by 6 %, so nothing downstream turns on the
choice.

**But the floor is transplanted across datasets, and that was never checked.**
0.322 is measured on `Acute_Oral_Toxicity.xlsx`, keyed by CASRN. The modelling
labels come from `ldtoxdb-classified.csv` (`NeglogLD50`), keyed by SMILES. No
overlap or agreement check between the two was performed. The *unit* transfer
is fine — mg/kg → mol/kg is a per-molecule constant shift, which leaves a
within-chemical SD unchanged — but the *noise* transfer assumes LDToxDB was
assembled with the same aggregation and curation. It may be a consensus set
(lower noise) or raw single records (0.257). Mitigating evidence from §1.3.1:
near-duplicate structures inside LDToxDB have a median label spread of 0.000,
which suggests considerable upstream deduplication. Fix: map CASRN → structure
for the Acute_Oral_Toxicity chemicals, intersect, and regress one on the other.

**Three smaller problems with 0.322 itself:**

1. **Selection bias.** Only 902 of 6,775 chemicals carry repeats, and a
   chemical gets re-measured because somebody doubted the first number or it
   is commercially important. Repeat-bearing chemicals are not a random sample
   of the label set, and the direction of the bias is not obvious.
2. **Censoring changes the retained population.** 3,855 records reading
   "> 5000 mg/kg" were dropped — correctly, you cannot average them in — but
   that truncates the low-toxicity tail, so 0.322 is conditional on
   uncensored measurements and may not describe the whole scale if the noise
   is heteroscedastic.
3. **CASRN grouping is imperfect.** Hydrates, salts and superseded registry
   numbers split one chemical into several groups and *understate* the spread.

None of these is fatal. The floor is roughly right and the project does not
hinge on 0.243 versus 0.257. State it as 0.25 ± 0.03 and move on.

## 1.5 Does "label coverage and DFT-model domain coverage are anti-correlated"
follow from `reports/09_strata.txt`?

**Partly. As a statement about rates, yes. As the practical conclusion the
notebook draws from it, no.**

The *rate* trend in the report is real and monotone in the fluorinated strata:
17.6 % → 55.2 % → 55.0 % → 67.9 % → 100.0 % in-partition-domain as fluorine
count rises. No argument.

But:

1. **The claim's force comes from the no-F stratum**, which contributes 12,486
   molecules at 2.0 % coverage. Those molecules are irrelevant to a PFAS
   platform, so including them makes the anti-correlation look dramatic while
   saying nothing about the screening space.
2. **n is not monotone**, so "label availability runs the opposite way" is not
   what the table shows: 262 molecules at 1 F but **424** at 2–3 F.
3. **The decisive quantity — in-domain labelled molecules — peaks in the
   middle, not at the low-F end.** Multiplying n by the coverage rate:
   1 F ≈ 46, 2–3 F ≈ 234, 4–6 F ≈ 61, 7–12 F ≈ 19, 13+ F = 17 (sum ≈ 377,
   matching the report). So "where your models are in domain, there is almost
   no data" is false in the middle of the range — 2–3 F gives 234 labelled,
   in-domain molecules, the largest block in the whole fluorinated set.

The binding constraint is not an anti-correlation. It is that **the fluorinated
labelled set is only 842 molecules / 345 clusters in total**, and the legacy end
(24 molecules, 9 clusters) is empty. Those are simpler and more defensible
statements, and step 8 already made the second one.

Calling the anti-correlation sentence "the single most useful sentence to come
out of this folder" is an overreach — particularly since the measurement that
was supposed to rest on it (set D) turns out, per §1.1, not to be a fluorinated
result at all.

## 1.6 Other overreaches and smaller items

- **"The experiment was not underpowered. … The effects really are small."**
  (step 7). Half right. Three sets detect 0.4–2.6 % changes, true. But §1.2.1
  says those SEs omit permutation variance, §1.3.2 says the cluster count that
  scales them is inflated, and §1.1 says the one positive result does not
  replicate on the fluorinated subset. The defensible version: *the experiment
  can see effects of a few percent of baseline MAE on the larger sets; the
  effects, where measurable, are of that order and are not demonstrably
  DFT-specific on fluorinated molecules.*
- **"That extends the domain to cover 82 % of the single-F molecules currently
  outside it."** (step 9). 82 % is just 100 − 17.6, the size of the current gap.
  It is presented as what new DFT training data would buy, which does not
  follow — nothing was measured about how far a domain extends when you add
  lightly fluorinated training compounds.
- **"That is applicability-domain gating, measured cleanly for the first
  time."** Not measured cleanly: no fingerprint control, single permutation,
  no multiplicity handling, and the strictest domain set (C) shows nothing.
- **`08_chain_length.py` self-reported bug** ("size explains N %" exceeding
  100 %) — correctly flagged and correctly ignored. Good practice.
- **`05_build_matrix.py` AD-score construction smells.** The line
  `q = QU.build_query_bitvector(smi) if not flags else PU.build_query_bitvector(smi, flags)`
  silently switches between the *partition* and *property* query builders
  depending on whether a flag list came out empty, and `one` (the solvent
  one-hot) is read from whichever loop iteration last defined it. It happens to
  work because the charge one-hot is always present, but the domain flags that
  define sets C, D and E hang off this line. It deserves an explicit assert.
- **The `predict.py` `model_dir='ML_Models'` bug is real and worth fixing**
  — the folder is right to repeat it. Confirmed present in the asset report.
- **`labels/ld50_rat_oral_aggregated.csv` is never used by anything
  downstream.** The modelling labels come from LDToxDB. Worth a one-line note
  so a future reader does not assume the aggregated file fed step 5.

## 1.7 What I would change before anything else is run

1. Average the null arm over ≥ 10 permutations; report between-permutation
   spread as a variance component in the MDE.
2. Add the `fpc6` arm (or put the Morgan fingerprint in the baseline) as a
   standing control. Without it, "DFT features help" is not a measurable claim.
3. Re-define clusters on their own merits and verify with the cross-cluster
   similarity check in `A1`. Re-derive every MDE from the corrected cluster
   count.
4. Dedup on InChIKey skeleton.
5. Pre-register the evaluation set. One set, chosen before the test, on
   fluorinated in-domain molecules. Stop reading four nested sets and quoting
   the one that clears its floor.
6. Rename `P` → `P(beats shuffled)`.
7. Rewrite step 9's conclusion 1. As it stands it is the folder's most
   confidently stated claim and it is false.

---

# Part 2 — Better endpoints

## 2.0 The feasibility rule, calibrated on this folder's own data

The task is to find an endpoint where a feature effect clears the detection
floor. The folder's four sets give an empirical calibration of that floor. From
`reports/07_contrasts.txt`, MDE as a percentage of baseline MAE against the
number of clusters K:

| set | K | MDE (% of baseline MAE) | MDE% × √K |
|---|---|---|---|
| A | 3,577 | 0.4 % | 24 |
| B | 345 | 2.6 % | 48 |
| C | 75 | 5.3 % | 46 |
| D | 224 | 2.5 % | 37 |

So for the small-to-mid sets, **MDE% ≈ 45 / √K**. Taking that as a working
rule (it is calibrated on a label with σ_y ≈ 0.9 and will shift somewhat with
label spread, but the ratio-to-baseline-MAE form absorbs much of that):

| independent structural clusters K | detectable effect, % of baseline MAE |
|---|---|
| 20 | 10 % |
| 34 | 7.7 % |
| 50 | 6.4 % |
| 100 | 4.5 % |
| 200 | 3.2 % |
| 500 | 2.0 % |

**The point this makes is the one the folder keeps circling.** n is not the
problem. On LD50 the *expected* feature effect was 1–6 % of baseline MAE, which
sits on top of the floor for any K you can realistically get. On an endpoint
where a DFT quantity is the rate-determining variable, the expected effect is
30–60 % of baseline MAE. **At that effect size, 30–50 structures is enough.**
This reverses the folder's intuition that more labels are needed: what is
needed is a bigger effect, and the way to get a bigger effect is to pick an
endpoint whose mechanism *is* one of the computed quantities.

Secondary point: for every PFAS-specific endpoint below, **the independent unit
is the compound, not the measurement.** Several datasets look large (1,227
sorption records) and have 47 compounds. Record counts are near-useless for
feature-effect detection; cluster counts are what matter.

## 2.1 Degradation and destruction — BDE is the rate-determining variable

### 2.1a Reductive defluorination by hydrated electrons (UV/sulfite) — **the top pick**

**What it is.** Percent of fluorine released as F⁻ after a fixed UV/sulfite
exposure (deF%, and molecular deF% normalised to parent decay). The users are
remediation engineers choosing a destruction technology and regulators asking
whether a replacement is destructible.

**Why these features are mechanistically central, not incidental.** The rate-
determining step is dissociative electron transfer: e⁻_aq attaches, the radical
anion forms, and a C–F or C–C bond cleaves. The barrier is governed by the
C–F BDE of the weakest bond and by the electron affinity / reduction potential
of the parent. **Your BDE model's actual output — a per-bond BDE vector with
the weakest bond identified 91.7 % of the time out of sample — is the physical
input to this endpoint.** Your reduction potential model supplies the electron-
attachment term. Nothing here is a proxy for anything; this is the mechanism.

**Primary data.**
- **Bentel et al., ES&T 2019**, *Defluorination of Per- and Polyfluoroalkyl
  Substances (PFASs) with Hydrated Electrons: Structural Dependence and
  Implications to PFAS Remediation and Management*. **34 PFAS**, deF% at 48 h
  with standard deviations in Table 1, covering PFCAs n = 1–10, FTCAs n = 1–8,
  perfluoro-dicarboxylic acids n = 1–10, PFSAs n = 1–4, 6, 8. The paper
  computes C–F BDEs at B3LYP-D3(BJ)/6-311+G(2d,2p)/SMD for every structure and
  relates them to the observed defluorination. Full text:
  https://www.enviro.wiki/images/f/f5/BentelEtAl2019.pdf ; SI on ACS figshare:
  https://acs.figshare.com/articles/Defluorination_of_Per-_and_Polyfluoroalkyl_Substances_PFASs_with_Hydrated_Electrons_Structural_Dependence_and_Implications_to_PFAS_Remediation_and_Management/7851419
  (ACS SI — check per-file terms; the figshare collection is
  https://acs.figshare.com/collections/.../4435877).
- **Raza, Xu, Yamijala, Lian, Kwon, Wong**, ChemRxiv 2019,
  DOI 10.26434/chemrxiv.9756557.v1 — the ML companion. **564 distinct C–F BDEs**
  computed at the same level, 414 train / 150 test, best FFNN MAD 0.70
  kcal/mol, R² 0.93. Note carefully: **these are computed BDEs as labels, not
  experimental defluorination.** This is a direct benchmark for *your BDE
  model* (your holdout MAE 1.065 kcal/mol on 10,444 BDEs over 545 parents is on
  a much larger set — a favourable comparison worth making in print), and it is
  the published precedent that the BDE → defluorination link is modellable.
- **Junming Ho (UNSW), 2025**, *Insights into the Defluorination of PFAS from
  Quantum Chemical Calculations and Machine Learning* — supplementary data,
  DOI https://doi.org/10.26190/unsworks/31135, handle
  http://hdl.handle.net/1959.4/104872, **CC BY 4.0**, optimised geometries
  (XYZ), descriptor CSVs and BDE values organised by thesis chapter. One
  sub-archive (`ch5_energies.tgz`) is ACS-copyright. **This is the single most
  directly reusable deposit I found for your BDE model** — an independent,
  openly licensed set of PFAS C–F BDEs to test transferability against.
- Follow-on experimental work exists and would extend n: *Enhanced Degradation
  of PFCAs by UV/Sulfite Treatment at pH 12*, ES&T Letters,
  https://pubs.acs.org/doi/10.1021/acs.estlett.0c00236 ; *Near-Quantitative
  Defluorination … with Integrated Oxidation and Reduction*, ES&T 55(10) 7052,
  https://pubs.acs.org/esthag/article/55/10/7052/383282/ ; and a 2026
  mechanistic UV/sulfite paper, https://www.nature.com/articles/s41467-026-72906-7.
  Pooling the UV/sulfite literature plausibly reaches **60–120 structures**.

**Feasibility.** 34 structures → floor ≈ 7.7 % of baseline MAE; at 60–120
structures → 4–6 %. Expected effect is far larger: deF% spans ~0 % to ~100 %
across the 34 compounds and the structural determinant *is* bond strength.
Headgroup and chain length alone will not reproduce the within-class ordering
(FTCAs degrade only for n ≥ 5, PFSAs behave unlike PFCAs at the same n) —
which is exactly the kind of variance a per-bond BDE vector should explain and
a size descriptor cannot. The 1 F → C8 fluorination range is not fully covered
(it starts around C1 perfluoro), but the FTCA series brings in partially
fluorinated structures, which is the replacement end.

**Caveats, stated plainly.** 34 compounds is small; the detection floor is
~8 %; the deF% labels have appreciable experimental spread (SDs are in Table 1
— use them to set your own label floor the way step 4 did, rather than
transplanting one); and the compounds within a class are a homologous series,
so a Tanimoto cluster will swallow several — the *effective* K may be nearer
15–20 than 34 (floor ~10 %). Still comfortably below a 30–60 % expected effect.

### 2.1b Electrochemical / oxidative destruction

**What it is.** Degradation rate constant, defluorination extent, and EE/O
(electrical energy per order) for anodic oxidation.

**Why the features are central.** Direct electron transfer at the anode is
governed by the **oxidation potential** — a quantity you model directly. For
PFCAs the initiating step is one-electron oxidation of the carboxylate, so the
oxidation potential is the rate determinant, and the subsequent unzipping is
BDE-controlled.

**Data.** *A machine learning-based framework toward predicting PFAS
degradation and defluorination in electrochemical oxidation with automated
EE/O estimation*, Desalination (2026),
https://www.sciencedirect.com/science/article/abs/pii/S0011916426009446 — I
could not retrieve the paywalled full text, so **I cannot confirm the number
of PFAS structures or whether the compiled dataset is released.** Treat as a
lead to check, not a confirmed dataset. The literature is fragmented across
single-compound studies; a compilation would be real work. Lower priority than
2.1a for that reason.

### 2.1c Microbial / enzymatic defluorination

Real and mechanistically BDE-linked (e.g. *Electron-bifurcation and fluoride
efflux systems in Acetobacterium spp. drive defluorination of perfluorinated
unsaturated carboxylic acids*,
https://www.biorxiv.org/content/10.1101/2023.12.13.568471.full.pdf), but the
number of structures per study is single-digit. **Not viable as a modelling
endpoint today.** Noted for completeness.

## 2.2 Application properties — what Nate specifically asked about

**Short answer: yes, extractable experimental CMC and surface-tension data
exists, and it is curated and openly licensed — but the fluorinated slice is
~50 compounds, and they are the long-chain legacy end, not the replacement
end. This is the mirror image of the LD50 problem.**

### 2.2a SurfPro / SurfPro2 — verified by direct inspection

**What it is.** A curated database of surfactants with experimentally
determined interfacial properties: pCMC, air–water surface tension at the CMC
(AW_ST_CMC), maximum surface excess Γ_max, minimum area per molecule A_min,
surface pressure at CMC (Π_CMC), and pC20 (the efficiency metric — the
concentration that lowers surface tension by 20 mN/m). Users: anyone
formulating a fluorine-free replacement who must prove it still wets, foams
and spreads.

**Where.** https://github.com/BigChemistry-RobotLab/SurfPro — data under
`data/`, every record carrying a literature reference. Paper: *SurfPro — a
curated database and predictive model of experimental properties of
surfactants*, https://www.hucklab.com/publications/surfpro-a-curated-database-and-predictive-model-of-experimental-properties-of-surfactants/.
**License: CC BY-NC-SA 4.0** (`LICENSE.md` in the repo) — note the NC clause
if the platform is ever commercial. A successor, **SurfPro2** (relational
database + curation workflow + repository), is published in RSC *Digital
Discovery* 5(10) 4063, https://pubs.rsc.org/dd/article/5/10/4063/1361383/ — I
could not retrieve its full text, so I have not verified its size.

**What is actually in it — I cloned it and counted** (`rdkit`, OECD-2021 PFAS
rule plus longest perfluoro-carbon run; script logic reproduced in this
review's working notes):

```
surfpro_literature.csv   1,503 records
  any fluorine                51
  OECD-2021 PFAS              50
  longest perfluoro chain >=4 47
  chain-length distribution   C4:8  C5:4  C6:22  C7:3  C8:9  C10:1
  fluorine-count distribution 4F:2 8F:1 9F:7 11F:4 12F:1 13F:15 15F:4 17F:9 21F:1 26F:7

  property coverage          ALL / fluorinated
    pCMC                    1,359 /  50
    AW_ST_CMC                 932 /  18
    Gamma_max                 700 /  18
    Area_min                  679 /  18
    Pi_CMC                    707 /   6
    pC20                      636 /   6

surfpro_train.csv + surfpro_test.csv (1,475 modelling records, 5 preset folds)
  any fluorine 47, OECD PFAS 47, chain>=4 44, pCMC labelled 46
```

**Why these features are mechanistically central.** CMC and pC20 are
free-energy quantities: ΔG_mic ≈ RT ln(CMC), and the driving force is transfer
of the tail from water to the micelle core. **That is logKow, almost by
definition.** Surface activity — Γ_max, Π_CMC, adsorption at the air–water
interface — is the air–water transfer term, i.e. **logKaw**, plus the
headgroup dipole governing headgroup–headgroup repulsion in the packed
monolayer. **Your dipole moment and your two partition coefficients are the
three physical terms in the standard thermodynamic treatment of this endpoint.**
Of all five endpoint families, this is where your *non-BDE* features have the
cleanest mechanistic claim. (HOMO–LUMO gap and the redox potentials are
incidental here — say so, and leave them out.)

**Feasibility.** Honest numbers: pCMC on the fluorinated slice is **n = 50**,
and after clustering a C4→C10 homologous series the effective K is more like
**10–15 → floor ~12–14 % of baseline MAE**. That is too thin to carry a
feature-effect claim on fluorinated compounds alone. Two ways to make it work:

1. **Train on all 1,359 pCMC records, evaluate stratified.** Hydrocarbon
   surfactants give the model the ΔG_mic → tail-length physics; the 50
   fluorinated compounds become a held-out stratum. This is exactly the
   "train broad, evaluate narrow" design the lab notebook raises as an open
   question in step 9's revised next steps — and here it is well motivated,
   because the mechanism is shared across fluorinated and hydrocarbon tails.
   The DFT-feature question then has K ≈ 400+ on the full set (floor ~2 %) and
   a stratified read on the fluorinated slice.
2. **Note the domain inversion and exploit it.** Your property models are
   in-domain at the *heavily* fluorinated end (100 % at 13+ F per
   `reports/09_strata.txt`), and SurfPro's fluorinated compounds are 13–26 F.
   **For the first time the labels and the model domain coincide.** This is the
   direct answer to step 9's "anti-correlation": the anti-correlation is a
   property of LDToxDB, not of the world. Switch endpoint and it inverts.

**The gap, stated clearly.** SurfPro has essentially **no replacement-end
fluorosurfactants** — one compound at 1 F, one at 2 F, one at 3 F. Short-chain
and fluorine-free replacement chemistry is what formulators are actually
developing, and it is thin in the public record. If there is a single experiment
worth funding with new measurements, it is CMC/γ for short-chain and
fluorine-free candidates.

### 2.2b PFAS-specific CMC compilation

*Prediction of critical micelle concentration for per- and polyfluoroalkyl
substances*, Creton, Barraud & Nieto-Draghi (IFP Energies nouvelles),
https://pubmed.ncbi.nlm.nih.gov/38591134/. Table S1 is on figshare:
https://figshare.com/articles/journal_contribution/Prediction_of_critical_micelle_concentration_for_per-_and_polyfluoroalkyl_substances/25567489
and contains experimental log CMC for perfluorocarboxylates and
perfluorosulfonates (including branched isomers), a perfluoroether carboxylate,
fluorotelomer surfactants and fluorinated quaternary ammonium salts.
**I could not download the file (proxy blocked it) so I have not counted the
rows and cannot state n.** Verify before relying on it. Likely overlaps
SurfPro's 50 but adds the cationic and ether classes, which SurfPro is thin on.
A related figshare deposit, *A Coarse-Grained Model Describing the CMC of
Perfluoroalkyl Surfactants in Ionic Aqueous Phase*,
https://acs.figshare.com/articles/dataset/.../28597558, is simulation output,
not measurement.

### 2.2c Fluorine-free firefighting foam surfactant database

*Database of Surfactant Structure and Properties to Aid in the Development of
Fluorine-Free, Fire-Suppressing Surfactants and Foams*, ACS Omega,
DOI 10.1021/acsomega.5c01726. **Both pubs.acs.org and the search-result
mirrors failed to fetch, so I cannot confirm its size, contents or license.**
The title is squarely on Nate's target — "does the replacement still do the
job" — and the AFFF-replacement community (DoD/SERDP, NIST) is the one
generating short-chain and fluorine-free application data. Worth ten minutes
on a browser that can reach ACS. Related SERDP/ESTCP project record:
https://serdp-estcp.mil/projects/details/07d70baf-a5c2-4265-b858-f72e217df6c7.

### 2.2d Oleophobicity / contact angle

*Machine Learning with Iterative Error-Driven Refinement for Predicting
PFAS-Coated Surface Wettability*, https://pmc.ncbi.nlm.nih.gov/articles/PMC13760661,
**CC BY 4.0**, data and code in `mg6c00228_si_001.zip`. **232 unique molecules**
— four head groups (–CHO, –COOH, –OH, –SO₃H) × 58 structures spanning **C1–C7
including branched isomers** — at five surface packing densities, water and
n-decane contact angles.

**This covers precisely the fluorination range the platform needs (C1–C7,
one fluorine upward), which is the range nothing else covers.** The catch is
decisive: **the labels are molecular-dynamics contact angles, not
measurements** (only a handful of experimental comparisons: a C6-treated nylon
fabric, an ODA-coated sheet, literature values). A model trained on these
predicts an MD simulator, not reality. Useful as a *sanity substrate* for the
feature question — if your DFT features cannot beat fingerprints on a clean
simulated endpoint with 232 structures across C1–C7, that is informative — but
it cannot support a hazard or performance claim.

### 2.2e Thermal stability and dielectric properties

I found **no compiled, structure-resolved experimental dataset** for either on
PFAS or fluorinated replacements. Not "it is small" — I could not confirm one
exists. Do not plan around these.

## 2.3 Treatment and sorption

### 2.3a Soil–water sorption (Kd / Koc) — best records-per-effort, worst clusters

*Modeling PFAS Sorption in Soils Using Machine Learning*, ES&T 59(15) 7678,
https://pubs.acs.org/esthag/article/59/15/7678/3663147/ , open text at
https://pmc.ncbi.nlm.nih.gov/articles/PMC12020356/.

- **1,274 Kd entries → 1,227 after outlier removal, covering 47 PFAS across
  451 soils/sediments from 47 studies.** Dataset in supplementary file
  `es4c13284_si_002.xlsx` (1.9 MB); companion tool
  https://hydrogeochem.geo.uni-tuebingen.de/pfas.
- **Chemical coverage is the best of any endpoint here:** PFCAs C2–C14,
  PFSAs C4–C10, perfluorophosphonic C6–C10, perfluorophosphinic C12–C16,
  FOSAs C4–C8, FOSAAs, FTOHs 4:2–10:2, FTS 4:2/6:2/8:2, GenX, ADONA,
  Cl-PFAES, and **cationic/zwitterionic PFAS** (FtSaB, FtSaAm, PFOSB, PFOAB,
  AmPr-FHxSA). Also: *Interpretable Machine Learning Mechanistically Identifies
  Distinct Roles of Iron and Aluminum Oxides in PFAS Soil-Water Partitioning*,
  https://pubmed.ncbi.nlm.nih.gov/43025789.
- **Why your features are central:** the published model's three PFAS-side
  features are **molecular weight, logKow and charge density**. One of the three
  is a model you already own, and the paper's own interpretation is that the
  hydrophobic-tail term drives log Koc. logKaw is irrelevant here; BDE is
  irrelevant here.
- **Feasibility — and this is the trap.** 1,227 records look like plenty. They
  are 47 compounds. The soil dimension (pH, CEC, organic carbon, texture)
  carries most of the variance and most of the records, and **a PFAS-side
  feature effect is detectable only across the 47 compounds** — K ≈ 47, likely
  ~20 effective clusters after collapsing homologous series → floor **8–10 %**.
  Worse, your logKow model is being asked to beat a feature (logKow) that the
  published baseline already uses, so the increment is "my logKow versus
  OPERA's logKow", which is a narrow and unexciting claim.
- **Caveat:** the entries are field- and lab-heterogeneous (94 from reported
  Koc, 184 from isotherm fits, the rest from single-point Kd), and soil
  properties were KNN-imputed from SoilGrids. Label noise will be large; measure
  it with the repeat structure the way step 4 did.

### 2.3b Air–water interfacial adsorption

*Quantifying the adsorption of PFAS and hydrocarbon surfactants at the
air–water interface: a systematic review and meta-analysis*, Water Research
(2025), https://www.sciencedirect.com/science/article/abs/pii/S0043135425008607
— **74 studies** (27 physical PFAS, 10 surface-science/modelling PFAS, 38
hydrocarbon surfactant), compiling K_aw and Langmuir parameters. **The page
does not state the number of distinct compounds or carry a data-availability
statement, so I cannot confirm the compound count or that the compilation is
released.** Also: *QSPR-based prediction of air–water interfacial adsorption
coefficients for nonionic PFAS with large headgroups*,
https://www.sciencedirect.com/science/article/abs/pii/S0045653523022294 , and
the Guo lab's open PDFs including C4–C10 PFCA interfacial adsorption,
https://guolab.arizona.edu/pdfs/publications/2022_Lyu_et_al_Air-water_interfacial_adsorption_C4-C10_SoTE.pdf.

**Mechanistically this is the single cleanest fit for logKaw** — K_aw *is* an
air–water partition coefficient at an interface. If the meta-analysis released
its compilation, this would rank above soil sorption. Verify first.

### 2.3c GAC and ion exchange

Plenty of literature (e.g. *Competitive adsorption of PFAS on activated
carbon*, https://www.sciencedirect.com/science/article/pii/S0304389426004401 ;
*Machine learning-based prediction and mechanistic insight into PFAS adsorption
on carbon-based materials*,
https://pubs.rsc.org/ra/article/15/56/48450/908978/ ) but I found **no single
compiled multi-PFAS isotherm dataset with released data**. Capacity depends as
much on the carbon as on the molecule, which splits the variance the wrong way
for a molecular-feature question, exactly as in 2.3a but worse. **Deprioritise.**

## 2.4 Bioactivity and binding

### 2.4a Serum albumin binding — **the best-characterised PFAS structure–activity set I found**

*An in vitro and machine learning framework for quantifying serum albumin
binding of per- and polyfluoroalkyl substances*, Toxicological Sciences 203(1)
67, https://academic.oup.com/toxsci/article/203/1/67/7762113 , **open access
CC BY-NC**, Tables S1–S7 in the supplementary zip.

- **65 PFAS congeners from 20 chemical classes** (plus 3 non-fluorinated fatty
  acid controls), measured by differential scanning fluorimetry against human
  serum albumin. **Quantitative endpoint: association constant K_a**
  (0.03–4.17 mM⁻¹) plus ΔT_m (1.10–20.6 °C) and a binary bound call. 46 of 65
  bound.
- **Structural coverage is unusually wide and includes the replacement end:**
  non-binders are the fluorotelomer alcohols, fluorotelomer
  acrylates/methacrylates, polyfluoroalkyl tetrols and hydrofluoroolefins;
  binders are all the acid-headgroup classes; mixed within polyfluoroalkyl
  amines, perfluoroalkyl amides, N-alkyl FASA/FASE, trifluoromethanesulfonates,
  methyl esters, diols and trifluoro-crotonates. **Trifluoromethyl and
  hydrofluoroolefin chemistry is in here** — that is the replacement space.
- **Why your features are central.** Albumin binding is hydrophobic-pocket
  partitioning plus an electrostatic headgroup interaction with Arg/Lys
  residues. **logKow is the pocket term and the dipole moment is the headgroup
  term.** The published model used ToxPrints + Saagar + OPERA physicochemical
  descriptors and reached R² 0.854 (SVR) on K_a and AUROC 0.936 on the binary
  call, which gives you a published baseline to beat rather than one you set
  yourself. BDE is irrelevant here; be explicit about that.
- **Feasibility.** K ≈ 65 compounds but across **20 classes**, so unlike the
  sorption datasets the structures are genuinely diverse and the effective
  cluster count should be close to the compound count — call it K ≈ 40–55,
  floor **6–7 %**. Protein binding is strongly chain-length and
  headgroup-driven, so the expected effect for a correct hydrophobicity term is
  well above that. **And a published external baseline removes the "what should
  I compare against" problem that made the LD50 work murky.**
- Companion: *Quantitative cross-species comparison of serum albumin binding of
  PFAS from five structural classes*, Toxicol Sci,
  https://dx.doi.org/10.1093/toxsci/kfae028 — adds species as a second axis.

### 2.4b Transthyretin binding

- *Screening the ToxCast Chemical Libraries for Binding to Transthyretin*,
  Chem Res Toxicol 37(10) 1670,
  https://pubs.acs.org/crtoec/article-abstract/37/10/1670/141423/ , open text
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13617627 . **1,512 chemicals
  screened** in an ANSA fluorescence displacement assay (EC50, EC20 in µM), but
  **only ~12 PFAS have an EC50 in the paper** (PFOA, PFOS, PFHxS, PFNA, PFDA,
  PFBS→PFUnA range). Data.gov record:
  https://catalog.data.gov/dataset/screening-the-toxcast-chemical-libraries-for-binding-to-transthyretin.
  Mechanistically a textbook PFAS target (T4 displacement), but 12 compounds is
  not a dataset.
- **Better:** *Human transthyretin (hTTR) binding affinities of PFAS*,
  Evangelista & Papa (Univ. Insubria), Zenodo,
  **DOI 10.5281/zenodo.17279729, CC BY 4.0**, one XLSX (`Dataset
  hTTR_PFAS_zenodo.xlsx`, 38 kB) of literature-collected in vitro binding
  affinities; companion paper DOI 10.3390/toxics13070590. **The Zenodo page
  does not state the compound count, so I cannot tell you n** — but a 38 kB
  spreadsheet of literature values is plausibly 50–150 PFAS, it is openly
  licensed, and it is a five-minute download. **Check this first among the
  bioactivity options.**

### 2.4c Fatty-acid binding proteins (FABPs / L-FABP)

*High-throughput protein target mapping enables accelerated bioactivity
discovery for ToxCast and PFAS compounds*,
https://www.biorxiv.org/content/10.1101/2025.03.20.644436.full.pdf — a 74-PFAS
library, **35 detectable by LC-MS and screened by affinity-selection MS against
50 human proteins**, yielding 35 compound–protein pairs including **16
validated FABP interactions with K_D from 0.02 to 149 µM**. Code and demo data:
https://github.com/huiUofT/EAS-MS ; co-crystal PDB 9NIU. Mechanistically
beautiful (long-chain PFECAs bind all seven FABPs, short-chain PFECAs bind
none — a chain-length switch that logKow should capture), but **16–35
quantitative points is a hypothesis, not a training set.**

### 2.4d PPARα / PPARγ

*Development of a QSAR model for predicting PPARα activation by PFAS based on
human in vitro data of a comprehensive panel of legacy and novel PFAS*,
https://pmc.ncbi.nlm.nih.gov/articles/PMC13086658/ — **34 PFAS congeners**
across PFCA, PFECA, PFESA, PFSA and FTS, endpoint **benchmark dose** (BMD at
1.5-fold induction, with BMDL/BMDU), Bayesian model averaging. Includes
HFPO-DA (GenX), HFPO-TA, ADONA, Nafion BP1/BP2, 8:2 Cl-PFESA — a genuinely
modern replacement panel. Data in Supplementary Material 3 (XLSX, descriptor
values + design matrix + screening of ~10,776 PFASSTRUCTV4 structures, of which
1,048 in domain). Published QSAR R² 0.92 train / 0.84 5-fold CV using 7
features. Also: *In vitro activity of a panel of PFAS, fatty acids and
pharmaceuticals in PPARα, PPARγ and ER assays*,
https://pmc.ncbi.nlm.nih.gov/articles/PMC9341220/ , and
*Binding of PFAS to PPARγ*, https://pubs.acs.org/doi/10.1021/acsomega.1c01304.

n = 34, floor ~8 % after clustering. Viable but no better than defluorination,
and the mechanism (ligand-pocket binding) favours logKow and shape over
anything else you compute.

### 2.4e ToxCast / Tox21 PFAS screening — most structures, worst signal-to-noise

The EPA PFAS libraries, with real counts from EPA's own pages:

- **`EPAPFASINV`: 430 PFAS**, the DMSO-soluble investigational set —
  https://comptox.epa.gov/dashboard/chemical_lists/EPAPFASINV
- `EPAPFASINSOL`: 43 procured but DMSO-insoluble
- `EPAPFAS75S1`: 74 unique chemicals (75 samples), read-across prioritised
- `EPAPFAS75S2`: 75 samples, NTP co-screen
- EPA + NIH tiered testing of **150 PFAS** with new approach methods
- Source: https://epa.gov/chemical-research/pfas-chemical-lists-and-tiered-testing-methods-descriptions
  (marked historic — check for a current page)

Concrete screens with released data:

- **Thyroid, 165 PFAS samples × 9 assays / 7 thyroid targets.** EPA ScienceHub,
  DOI https://doi.org/10.23719/1528672 , XLSX listed at
  https://pasteur.epa.gov/uploads/10.23719/1528672/Degitz_Thyroid_PFAS%20screening_230203.xlsx
  (data.gov record: https://catalog.data.gov/dataset/pfas-in-vitro-data-set ;
  ScienceHub license, access level public). **I could not download it — the
  sandbox proxy refused the host — so the URL is confirmed as listed by
  data.gov but not verified by me.** Paper: *In vitro screening of PFAS for
  interference with seven thyroid hormone system targets across nine assays*,
  https://www.sciencedirect.com/science/article/abs/pii/S0887233323002114.
- **Sodium iodide symporter, 149 unique PFAS** (173 blinded samples),
  38 inhibited ≥ 20 %, 25 ≥ 50 %, AC50/absEC50 reported —
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12050117/
- **147 PFAS** in human primary-cell phenotypic screening (BioMAP) —
  https://cfpub.epa.gov/si/si_public_record_report.cfm?dirEntryId=357674&Lab=CCTE
- Houck et al., *Toxicology* 2021 (PMID 33944624 is the IJT ToxPi paper —
  23 PFAS; the Houck bioactivity-profiling paper is
  https://www.sciencedirect.com/science/article/abs/pii/S0300483X21001128 ,
  which I could not fetch, so **I have not verified its PFAS count**).
- Everything lands in **invitrodb**, currently **v4.2**, on EPA figshare
  record https://epa.figshare.com/articles/dataset/ToxCast_Database_invitroDB_/6062623
  (versioned; latest figshare version 14, 2025-09-03) and via
  https://epa.gov/chemical-research/exploring-toxcast-data-downloadable-data.

**Assessment.** This is the only place with 150–430 PFAS carrying quantitative
endpoints, and the structures span the whole fluorination range. **But the
labels are terrible for a feature-effect study:** 38 of 149 active in one
assay, 25 of 149 strongly so, which after an in-domain filter leaves a
handful of positives; and in vitro AC50s are confounded by cytotoxicity,
solubility and assay interference (301 of 1,813 chemicals had to be dropped
from the TTR screen for autofluorescence alone). A mechanistic quantity like a
BDE or a dipole has no privileged relationship to "fraction of 1,000 assays
fired." Use this library to *select compounds* and as an orthogonal check; do
not make it the primary endpoint.

## 2.5 Bioaccumulation and toxicokinetics — do not start here

- **Fish BCF: 33 PFAS** with experimental log BCF (Burkhard 2021 compilation),
  used in *Predicting bioconcentration factors (BCFs) for PFAS*, Chemosphere,
  **CC BY 4.0**, https://www.sciencedirect.com/science/article/pii/S0045653524020435 .
  Range PFBA (C4) → PFOcDA (C18), carboxylic/sulfonic/phosphonic/phosphinic
  acids and fluorotelomers; published MLR R² 0.924 / Q²_LOO 0.882 on four
  descriptors; applied to 2,522 NORMAN PFAS. Supplementary SI1 holds the raw
  data, though the formal data-availability statement says "available on
  request" — inconsistent, so verify. Field log BAF exists for 12–13 PFAS. See
  also read-across/q-RASPR work,
  https://www.sciencedirect.com/science/article/abs/pii/S004896972501647X , and
  a 4,950-PFAS *predicted* BAF screening set (predictions, not measurements),
  https://www.sciencedirect.com/science/article/abs/pii/S0304389425005862 .
- **Serum half-life: 11 PFAS, 91 data points** (50 distinct species × sex),
  human/monkey/mouse/rat, PFBA–PFDA, PFBS/PFHxS/PFOS, GenX, F-53B. Dawson
  et al., *Toxics* 11(2) 98, https://www.mdpi.com/2305-6304/11/2/98 ,
  **CC BY**, scripts and data at
  https://github.com/USEPA/CompTox-PFASHalfLife , training set in
  Supplemental S2 (XLSX).

**33 compounds and 11 compounds are below any useful floor** (≈8 % and ≈15 %
of baseline MAE respectively, and the 11-compound set is mostly a
species/sex design, not a chemical one). The published models already hit
R² 0.92 with four descriptors, so there is no headroom to contest. Both are
*validation* targets — check that your logKow is sane on PFAS by reproducing
the BCF trend — not modelling targets.

---

# Ranking

**1. Reductive defluorination by hydrated electrons (UV/sulfite), deF%.**
Test this first. It is the only endpoint where your *strongest* asset is the
*governing physical quantity*: the BDE model identifies the weakest bond
correctly 91.7 % of the time out of sample, and dissociative electron transfer
at the weakest C–F bond is the rate-determining step. Reduction potential
supplies the second mechanistic term. deF% spans ~0–100 % across Bentel's 34
compounds, so the expected effect is 30–60 % of baseline MAE against a
detection floor of 8–10 % even at K ≈ 15–20 effective clusters. The Bentel
2019 paper hands you deF% *and* DFT BDEs for the same 34 structures, so your
model can be benchmarked against the reference calculation and against the
experiment in one pass. And the UNSW/Ho deposit (CC BY 4.0,
DOI 10.26190/unsworks/31135) is an independent, openly licensed PFAS C–F BDE
set to test transferability on before touching the experimental labels. The
cost of being wrong is one afternoon.
*Risk: n is small and partly homologous. Mitigate by pooling the pH-12 and
integrated-oxidation-reduction follow-ups and by reporting the label floor from
Table 1's own standard deviations rather than transplanting one.*

**2. Human serum albumin binding, K_a — best bioactivity option.**
65 congeners, 20 structural classes including fluorotelomer alcohols,
acrylates, tetrols and hydrofluoroolefins, so the replacement end is genuinely
represented; open access; a published external baseline (R² 0.854) to beat
instead of one you set yourself; effective K ≈ 40–55 because the classes are
diverse rather than homologous. logKow is the pocket term and the dipole is the
headgroup term — a clean mechanistic story for two of your six properties, and
an honest "BDE does not belong here."
*Check Zenodo 10.5281/zenodo.17279729 (hTTR, CC BY 4.0) the same afternoon — if
it holds 50+ PFAS it may be comparable and it costs one download.*

**3. SurfPro pCMC / pC20 / Γ_max — the application-property answer Nate asked
for, with a caveat he needs to hear.**
Yes, extractable experimental fluorosurfactant CMC and surface-tension data
exists: 1,359 pCMC records, of which **50 fluorinated (47 at chain ≥ 4,
13–26 fluorines)**, CC BY-NC-SA, on GitHub, counted by me rather than quoted.
CMC is a transfer free energy, i.e. logKow; surface activity is logKaw plus the
headgroup dipole — the cleanest mechanistic claim your non-BDE features have
anywhere. Run it as train-broad / evaluate-stratified: 400+ clusters on the
full set, 50 fluorinated held out. **And note the inversion: here the labels sit
exactly where your property models are in domain (13+ F → 100 % coverage).
Step 9's anti-correlation is a property of LDToxDB, not of chemistry.** The
caveat: SurfPro contains essentially no short-chain or fluorine-free
replacement surfactants (one compound each at 1, 2 and 3 fluorines). If
anything in this project justifies new measurements, it is CMC and surface
tension for replacement candidates.

**4. Air–water interfacial adsorption coefficient K_aw** — mechanistically the
purest logKaw test that exists, *if* the Water Research meta-analysis released
its compilation. Thirty minutes of checking decides whether it belongs at #2.

**5. Soil–water Koc** — widest chemical coverage of any endpoint here
(C2–C18, cationic and zwitterionic PFAS included), 1,227 released records, and
a deployed public model to compare against. But 47 compounds, the soil axis
carries most of the variance, and the incumbent baseline already uses logKow,
so the achievable claim is narrow.

**Below the line:** PPARα (34 PFAS, no advantage over #1), FABP binding
(16–35 points), MD-simulated contact angle (232 structures covering exactly the
right C1–C7 range, but the labels are simulations), ToxCast/Tox21 PFAS
bioactivity (150–430 structures but sparse, confounded labels and no
mechanistic link to a BDE or dipole), BCF (33), serum half-life (11),
GAC/ion-exchange (no compiled dataset found), thermal and dielectric properties
(no dataset confirmed to exist).

**What I could not confirm, so do not plan around it:** the Creton PFAS-CMC
table size; the ACS Omega fluorine-free foam database; the electrochemical
oxidation compilation; the air–water meta-analysis compound count and data
release; the Degitz thyroid XLSX contents; the hTTR Zenodo compound count; the
Houck 2021 PFAS count; SurfPro2's size.
