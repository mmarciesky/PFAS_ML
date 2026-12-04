# The tribology claim is dead. The replacement is narrower and stronger.

Round 4, 2026-11-25. Rule 9 observed — nothing downloaded; all figures from landing pages,
abstracts, tables and data-availability statements.

---

## VERDICT: the universal claim is FALSIFIED

> ~~"Every published polymer-tribology ML model is an interpolator over one formulation's
> test matrix."~~

**Two of five models opened vary composition across multiple levels AND use composition as
an input feature.** The UHMWPE/SiC paper flagged as a likely counterexample is one; a second,
independent one was found that nobody in the project knew about.

### The wording to use from now on

> In the five polymer-tribology ML models verified (Yan 2024, Yadav 2024 glass-PTFE,
> Hassan 2022 filled-PTFE, Nasir 2023 UHMWPE/SiC, Kumar 2026 epoxy-jute/LDS), composition
> enters the model in only one of two ways: as a **single scalar loading fraction of one
> fixed filler chemistry** (SiC 1/4/7 wt%; LD-sludge 0–25 wt%), or **not at all** — the
> remaining features are test conditions (load, sliding speed, sliding distance, grit size,
> temperature). **No model uses a structure-level or molecular descriptor of the polymer or
> filler, and no model holds out an unseen composition: every split is random over runs, so
> each composition present appears in both train and test. Test compositions held out = 0 in
> all five.** The open niche is therefore not "models that vary composition" — those exist —
> but **transferability to an unseen chemistry**, which no incumbent has demonstrated or
> attempted to measure.

Defensible on n=5 verified. **It still supports tribology as a flagship endpoint, but on a
different argument than the project has been making.**

---

## The five ledgers

### 1. Yan et al., *Polymers* 2024, 16(3), 356
`https://www.mdpi.com/2073-4360/16/3/356`
**Also indexed as PMC10857071 and PubMed 38337245 — the same paper. Do not chase it as a
sixth source.**
- Compositions: **1** (PTFE 65 / PI 5 / mica 30 wt%). Composition not a feature.
- Features: temperature, load, speed — *inferred*, not stated.
- **Test compositions: 1 present, 0 held out.**
- Route: **PFAS-ROUTE only, no comparator.** nF>0; fluorine density *inferred* from the
  repeat unit: 4 F / 6 atoms = 0.67 atom fraction, ~76 wt% F in the PTFE phase, ~49 wt% in
  the bulk composite.

### 2. Yadav et al., *Polymers* 2024, 16(18), 2666 — **the brief was wrong about this one**
`https://www.mdpi.com/2073-4360/16/18/2666` (= PMC11435934; **PMC was CAPTCHA-walled, read
via publisher**)
- Compositions: **1** — PTFE 80% / glass 20% **by volume**, *read-from-table*. The
  "10–30% glass" in §2.1 is background prose, not tested levels. **Glass content is fixed, so
  it is not a feature.** So this is a **second confirmation of the Yan pattern, not a
  counterexample.**
- Features *stated-in-text*: load, sliding velocity, sliding distance. Interface temperature
  and roughness appear in the abstract as wear factors but are **not** inputs.
- Data: L25 array, 25 conditions; Table 4 shows 3 trials each = 75 measurements, while the
  text says "repeated twice." **Whether 25 averaged rows or 75 values were modelled is not
  stated.** Rule 4: records 25 or 75 (UNCERTAIN) / **compositions 1** / references 1.
- Split: 80:20 *stated*, sizes never given, method unspecified; 5-fold CV for tuning.
  **Split artefact: the headline R² in the abstract and conclusions are TRAINING values.**
- Metrics *stated*: test R² — LR 0.81, **GB 0.94**, RF 0.85. Train R² — 0.91 / 0.97 / 0.94.
  Test RMSE — 5.04e-6 / 3.09e-6 / 4.7e-6. **LR train RMSE printed as 3.52×10⁶ — an obvious
  sign error.**
- Code/weights: none. Licence CC BY 4.0 per footer, metadata says CC BY 3.0 — inconsistent.

### 3. Hassan et al., *Sci Rep* 2022, 12:10607 — **a third category the binary missed**
`https://www.nature.com/articles/s41598-022-14629-5` (= PMC9213422, read via publisher)
- Compositions: **3** — neat PTFE, **CF25**, **BF40**, *stated*. **Loading levels are never
  stated**; 25 and 40 wt% is *inferred from the grade labels only*. **Rule 6: these are
  trade-style grade designators, not compositions — the paper has no composition table.
  Exactly the "PEEK 450F" trap pattern.**
- **It spans 3 compositions and still declines to use composition as a feature** — the three
  materials are three separate analyses, not a composition variable. So it neither supports
  the universal claim nor counts as a cross-composition model.
- Features *inferred* from the abstract: load, grit size, sliding distance, speed. **The SVR
  input vector is never explicitly stated.**
- Data: L27 array, 27 trials run twice → 27 averaged points, 54 raw tests.
- Split: 70:30 *stated*, ≈19/≈8 *inferred*, **by run not by composition**. **Artefacts: the
  text claims both a single 70/30 split and k-fold CV; "calibration" and "validation" used
  undefined.**
- Metrics, *inconsistent*: plain SVR-µ MAPE **61%** ("extremely poor"), SVR-Ks MAPE 29%.
  Hybrids SVR-HHO R² >95%, MAPE 3%; SVR-PSO mean error 10.57%. **RMSE given as both "<1%"
  and 0.000001. Do not quote a single headline number from this paper.**
- **Test compositions: 3 present, 0 held out.** Route: PFAS-ROUTE, nF>0 throughout.

### 4. Nasir et al., *Polymers* 2023, 15(20), 4057 — **THE COUNTEREXAMPLE, and it is worse than the claim it kills**
`https://www.mdpi.com/2073-4360/15/20/4057` (= PMC10610110)
- Compositions: **3 SiC loadings — 1, 4, 7 wt%** of total polymer weight, *read-from-table*.
- **Features *stated*: SiC loading, consolidation pressure, holding time. Composition IS an
  input feature.** This is what kills the universal claim.
- **But it is a weak counterexample and the project should say so:** composition is a
  **single scalar wt% of one fixed filler**, not a descriptor, and the other two features are
  **processing** parameters rather than service conditions.
- **The serious problem — Rule 1:** **9 experimental runs** (Taguchi L9). The models were
  trained on **1,499 points generated by interpolation functions** from those 9.
  **1,490 of 1,499 rows are model-generated, not measured**, dataset-level provenance, no
  per-row flag. Rule 4: records 1,499 / **compositions 3** / references 1.
- **Split artefact, severe:** a random split over interpolated points **guarantees that
  points interpolated between the same two measured runs land in both train and test.** The
  near-perfect metrics are an artefact of that, not performance.
- Metrics *read-from-table* (test, COF / SWR): SVM **0.9999 / 0.9998**, RF 0.9827 / 0.9861,
  KNN 0.98891 / 0.99098, ANN 0.97847 / 0.95569, DT 0.9367 / 0.9579. **§3.1 claims all five
  sit in R² 0.95–0.99, contradicting its own table.** SVM epsilon given as 0.00005 in §3.1.4
  and 0.00001 in Table 3.
- **Test compositions: 3 present, 0 held out.**
- **Route: PFAS-FREE-ROUTE — the project's first PFAS-free tribology comparator.** **nF = 0**:
  UHMWPE (C₂H₄)ₙ + SiC. PTFE appears only in the Introduction as prior art, so this is a
  comparator **material**, not a comparator **study** — there is no head-to-head.

### 5. Kumar et al., *Sci Rep* 2026 — **SECOND, INDEPENDENT COUNTEREXAMPLE, not in the brief**
`https://www.nature.com/articles/s41598-026-52164-9` — "Comparative machine learning analysis
of wear characteristics in industrial waste-filled epoxy-jute composites."
- Compositions: **6** — S0–S5, LD-sludge at **0, 5, 10, 15, 20, 25 wt%**, jute fixed at
  20 wt%, *stated*. **More composition levels than any other paper found.**
- **Features *stated*: sliding velocity, sliding distance, normal load, filler content.
  Composition IS an input feature.**
- Data: 30 wear-rate runs. Split random 80:20, **24 train / 6 test runs**, *stated*, **by run
  not by composition.**
- Metrics *stated*: wear rate R² — DT 0.9994, RF 0.9908, GB 0.9999, XGB 0.9999.
  **Artefacts, severe: several R² are exactly 1.0000 (DT and GB on microhardness, density,
  voids), the DT figures are described as TRAINING results, and the text never states
  clearly whether the rest are held out. The physical-property models are 4 train / 2 test
  specimens — effectively no test set.** Density RF MAE given as both 0.00837 and 0.0015.
- **Test compositions: 6 present, 0 held out.** Route: **PFAS-FREE-ROUTE**, nF = 0.

**Rule 2 note:** no RDKit match was run — none of the five is a structure-bearing dataset.
nF and density are derived from stated repeat units and tagged *inferred*.
**Rule 6: all five materials are composites, i.e. mixtures, with no machine-readable
structure anywhere.** How each represents composition: Yan not at all · Yadav not at all
(fixed) · **Hassan grade labels only, the worst case** · Nasir scalar wt% · Kumar scalar wt%.
**That spread is exactly what decides generalisation, and only the last two represent it.**

---

## The four Rule 0 rewrites

**1. Dynamic surface tension** — bounded fact plus the incumbent's own criterion:

> In DST-SurfDB's 10–100 ms window, **no series of either chemistry reaches 22 mN/m**.
> Lowest in-window values: **37.14 mN/m (fluorinated)**, **26.55 mN/m (non-fluorinated)**.
> **47% of series have no in-window point at all**, so the two bests are not drawn from
> comparable coverage. The incumbent's stated criterion is dynamic surface tension at a
> specified adsorption time, by maximum-bubble-pressure tensiometry, mN/m, per series.
> **No incumbent model predicts DST from structure; the quantity is measured.** The 22 mN/m
> figure does not appear as a threshold in the source and should not be attributed to it.

**2. Crystallisability / crystallinity** — compliant version:

> The incumbent crystallinity model uses **14 LASSO-selected descriptors plus measured T_m
> as an input feature** — it requires a measurement of the same thermal transition it is
> predicting around, so it is not a structure-only model. **PoLyInfo does not file degree of
> crystallinity as a polymer property: it files it as a specimen attribute beside orientation
> and crystal type.** Rule 1 consequence: a PoLyInfo crystallinity value is keyed to a
> specimen, not a structure, and cannot be joined on SMILES without losing the specimen key.
> No claim is made about whether structure-level descriptors could predict either quantity.

**3. Cured-film surface free energy — THE PROJECT'S CLAIM WAS FACTUALLY WRONG.**
Sena et al., *J. Phys. Chem. B* 2025, 129:2739 (PMC11912489), opened and read:

> The incumbent reports **two models**, and "the only ML model feeds the measurement in" is
> **false**.
> - **Model 1 — 14 features F_2–F_15, including measured surface energy (F_2) and measured
>   roughness (F_3).** RMSE **5.7°**, MAE 3.7°, R² **0.86**; fit y = 0.75x + 21.4.
> - **Model 2 — both measured inputs removed. 12 features** (count *inferred*): MD solvation
>   free energy plus 11 RDKit descriptors — sp3 and sp2 counts, fraction sp3 C, H-bond
>   acceptors and donors, LogP, non-H atom count, average MW, MW excluding H, H count,
>   valence electron count. RMSE **6.5°**, MAE 4.1°, R² **0.82**; fit y = 0.67x + 27.1.
>
> **A computation-only model exists and loses only 0.04 R² and 0.8° RMSE.** Rule 7 flag on
> both: **LOOCV used for tuning AND for reported performance, on 26 points, no held-out
> test** — so both numbers are optimistic and **the 0.04 gap sits inside that scheme's
> noise.** Reported limitation: Model 2 over-predicts low contact angles and under-predicts
> high ones. **Target is water contact angle, not surface free energy directly.**

**4. Polymer-tribology interpolation** — replaced by the bounded wording above. The
compliant record is the per-paper feature lists; the generalisation and the inference that
structure-level features would add value are both struck.

---

## Contradictions of the brief

1. **The universal claim is false** — two of five use composition as a feature, one across
   six levels.
2. **"A single multi-composition model falsifies it outright" was too generous to the
   counterexamples.** Nasir trains on 1,490 interpolated rows from 9 real runs and splits
   randomly — **it is more of an interpolator than Yan, not less, despite having composition
   as a feature. "Multi-composition" and "not an interpolator" are independent properties and
   the project should stop treating them as one test.**
3. **Hassan spans 3 compositions without using composition as a feature** — a third category
   the binary does not accommodate.
4. **Yadav is single-composition** (20 vol% glass, fixed) — not a counterexample, a second
   confirmation.
5. **Rule 5 now has two PFAS-free tribology comparators** (Nasir, Kumar). Neither has a PFAS
   arm, so comparator materials with no head-to-head. Deciding endpoints remain specific wear
   rate (mm³/N·m) and coefficient of friction.
6. **All five have a split artefact and four of five report at least one internally
   inconsistent number.** Two new entries for the project's artefact list:
   **random split over interpolated points generated from 9 measured runs**, and
   **R² printed as exactly 1.0000 on training data presented alongside test metrics.**

## Unreached — exact URL and the one settling query

- **`https://link.springer.com/article/10.1007/s42452-026-08663-5`** — 2026 review of ML for
  tribological properties of fibre-reinforced thermoset nanocomposites. **Site client_error,
  not a CAPTCHA. The highest-value unread item in the branch:** a review is the only source
  that can turn "no model I found uses structure descriptors" into "no model does."
  Query: **does it name any surveyed tribology model whose inputs include a molecular or
  quantum-chemical descriptor rather than process/condition parameters?** Try the DOI or
  `link.springer.com/content/pdf/10.1007/s42452-026-08663-5.pdf`.
- `https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12163795/` — PC/PBT/GNP nanocomposite
  tribology ML. **Probable third counterexample and the first with two varying components.**
  Query: **is GNP wt% an input feature, and is the PC:PBT ratio also varied?** Find the
  publisher copy rather than retrying PMC.
- `https://onlinelibrary.wiley.com/doi/10.1002/app.57634` — flax-steel-epoxy hybrid.
  Query: **does the feature vector include the flax:steel ratio?** Best remaining candidate
  for two composition variables.
- `https://www.nature.com/articles/s41598-022-14629-5` at offset 100000 — **the exact wt% of
  carbon in CF25 and bronze in BF40, and the explicit SVR input list** (Tables 9–10 + Data
  Availability). One call.
- `https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11820021/` (epoxy coating) and
  `https://pmc.ncbi.nlm.nih.gov/articles/PMC13338436/` (PLA/rice-husk biochar) — plausible
  multi-loading PFAS-free comparators. **Would add to n but cannot change the verdict.**
