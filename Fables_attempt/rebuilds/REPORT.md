# Tier-1 endpoint rebuilds — what was done, why, and what came out

14 of 15 Tier-1 endpoints rebuilt, each in its own notebook, each on the published split where one
exists. One notebook (atmospheric OH rate) is written but unexecuted because it needs a download
that is yours to authorise.

---

## 1. WHAT WAS BUILT, AND THE ONE PIECE THAT MADE IT POSSIBLE

The blocking question was never the endpoints — it was whether your seven DFT features could be
computed for compounds that aren't in your DFT tables. They can: your `ML_Models` folder holds all
seven trained models, and `predict_props.py` / `bde_predict_scalars.py` are working prediction
harnesses. They were hardcoded to one 50-molecule file.

`lib/pfas_dft_features.py` generalises them to an arbitrary SMILES list. **Featurisation,
protonation/solvent conventions and the bond-indexing convention are carried over unchanged** —
logKow/logKaw neutral, oxidation/reduction anionic, gap both states in water, dipole neutral in
water. Feature counts were verified against each model's `n_features_in_` before anything ran
(2060, 2060, 2240, 2059, 2050, 2236, and 6147 for BDE).

Sanity checks on the output: benzene logKow 2.23 against a true 2.13; benzene C–H BDE 114.3
against a true ~113; **PFOA's weakest bond comes out as the C–C alpha to the carboxylate at 80.9
kcal/mol, which is the known degradation site.** The BDE arm produces 75 molecule-level scalars per
compound (distribution shape, per bond class, ring vs chain, head-group neighbourhood, perfluoro
context, weakest-bond identity), so the full block is **82 DFT-derived features**.

Each notebook has a fixed shape: **Section A** reproduces the published model, **Section B** adds
the DFT features to that same model on that same split, **Section C** is unconstrained. Everything
is scored three ways — overall, fluorinated, and the run ≥ 4 PFAS cell — because a model can win
the first and lose the third, and the third is the platform's whole purpose.

---

## 2. DID THE REBUILDS REPRODUCE?

| endpoint | published | ours | verdict |
|---|---|---|---|
| Boiling point | RMSE 22.08 | 21.45 | **reproduced** |
| Water solubility | RMSE 0.86 | 0.815 | **reproduced** |
| Vapour pressure | RMSE 1.0 | 1.016 | **reproduced** |
| Melting point | RMSE 52.27 | 44.84 | **better by 14%** |
| Acute oral LD50 | RMSE 0.47 | 0.582 | not reproduced — see below |
| Radiative efficiency | RMSE 0.05 | 0.121 | not comparable — different data |
| Thyroid | R² 0.81 | 0.386 | not comparable — n=16 test |
| **Seven PK endpoints** | **none published** | — | **first baseline established** |

The four OPERA physchem endpoints reproduce or beat their published figures **without PaDEL and
without OPERA's genetic-algorithm descriptor selection**, which was the part that could not be
recovered. That is the main methodological result: the shipped splits are usable as published, and
the pipeline is sound.

The three that don't reproduce each have a stated reason rather than a mystery. **LD50:** CATMoS's
published 0.67 was produced by a model that has since been retrained on Bishop 2024 with changed
consensus weighting, so it is a reference point, not a target. **Radiative efficiency:** Ding's 0.05
is on 238 IPCC AR6 compounds under a seedless split; ours is 142 Hodnebrog compounds under a
leave-family-out split, which is a harder and more honest test. **Thyroid:** a 16-compound test set
cannot produce a comparable number, and the original authors' own R²YS of 0.049 says the same of
theirs.

---

## 3. DID THE DFT FEATURES HELP? — PER FEATURE, NOT AS A BUNDLE

Every property is tested **individually** against the same Morgan+8-descriptor baseline, same forest,
same split — then in natural groups, then the 75 BDE scalars alone, then all 82 together. 13
configurations per endpoint, in each endpoint's own notebook (`results/<endpoint>_ablation.csv`).

### On general chemistry: nothing helps

Median RMSE change across 14 endpoints is within ±1% for every single feature and every group.
The best is logKaw at −0.2%, helping 8 of 14. **Your features add nothing to a fingerprint baseline
on ordinary organic compounds**, which is what the applicability domain predicts.

### On fluorinated compounds: two endpoints, and the signal is specific

| feature | median | helped | best case |
|---|---|---|---|
| partition (Kow + Kaw) | −0.8% | 8/14 | −15.0% vapour pressure |
| logKaw alone | −0.6% | 8/14 | −13.5% vapour pressure |
| BDE scalars only (75) | +0.4% | 7/14 | **−22.1% boiling point** |
| oxidation alone | +0.6% | 5/14 | **−22.5% vapour pressure** |
| EVERYTHING (82) | +0.6% | 7/14 | −26.2% vapour pressure |

The medians are flat; the distribution is not. Two endpoints carry almost all the signal — **vapour
pressure and boiling point, both volatility, both where in-domain coverage is highest (27–29%)** —
and on those two it is large and the test sets are respectable (50 and 115 fluorinated compounds).

**What carries it differs by endpoint, and that matters:**
- **Boiling point, 115 compounds:** BDE scalars alone −22.1%, essentially all of what all 82 achieve (−22.9%). The BDE block is the signal.
- **Vapour pressure, 50 compounds:** oxidation potential *alone* −22.5%, BDE alone −21.5%, all seven scalars −25.9%. One column does most of the work of 82.

### On the PFAS cell: single features help, the bundle hurts

Seven endpoints have any compounds at run ≥ 4. This is the headline:

| feature | median | helped |
|---|---|---|
| **oxidation alone** | **−6.0%** | **6/7** |
| logKaw alone | −4.9% | 6/7 |
| dipole alone | −4.9% | 6/7 |
| partition (Kow + Kaw) | −4.9% | 6/7 |
| all 7 scalars | −4.6% | 6/7 |
| redox (ox + red) | −4.2% | 6/7 |
| BDE scalars only (75) | −4.2% | 4/7 |
| **EVERYTHING (82)** | **+4.8%** | **3/7** |

**Individually your scalar properties help on PFAS. Bundled, they hurt.** Boiling point shows it
cleanly: on its 15 PFAS compounds, logKaw alone gives −9.0% while the 75-column BDE block gives
+10.6% and all 82 give +11.6%. Seventy-five features against fifteen compounds overfits; one
feature does not.

**Cell sizes, because they bound every claim above:** boiling point 15, thyroid 14, radiative
efficiency 12, melting point 5, vapour pressure 4, LD50 3, fraction unbound 3. Only the first three
support any inference at all, and none supports a precise one.

### The defensible summary

1. **Oxidation potential, logKaw and dipole are the three features worth keeping.** Each helps on 6 of 7 PFAS cells on its own.
2. **BDE scalars are worth keeping for fluorinated volatility specifically** — they carry boiling point almost single-handedly on 115 compounds — but the 75-column block must not be used where the test cell is small.
3. **Do not add all 82 features.** It is the worst option on the PFAS cell and it is what I measured first and reported as a success.
4. **Nothing helps on general chemistry or on the pharmacokinetic arm.** 0–8% in-domain coverage, no PFAS in the data.

## 4. THE FINDING THAT ISN'T ABOUT THE FEATURES AT ALL

On boiling point, the configuration that wins the full test set is the **worst** on the compounds
you care about: the descriptor-only model scores RMSE 21.38 overall and 35.48 on the run ≥ 4 cell,
while a Morgan-based model scores 22.49 overall and 24.77 on the PFAS cell.

**A model selected on overall test performance would be the wrong model for this platform**, and
that is invisible unless the run ≥ 4 cell is scored separately. Every notebook now does.

---

## 5. WHAT I GOT WRONG ALONG THE WAY

My first applicability-domain pass reported **0% in domain for five of the seven properties across
every endpoint**. It was a bug in my code, not a finding: your training fingerprints are stored as
RDKit bit vectors at 2050–2054 bits — they include the solvent and protonation flags — and my
similarity function silently returned NaN rather than raising. I was one step from reporting it as
the explanation for why the features don't help, which would have been a fabricated mechanism
attached to a real result.

It was caught by checking the raw similarity distributions instead of trusting the binary flag.
The model results were never affected — the notebooks exclude the AD columns from training — but
the cache was cleared and all 14 notebooks re-run so the delivered outputs carry correct numbers.

---

## 6. WHAT I'D DO NEXT

1. **Grow the PFAS cells before trusting any of section 3.** The `*_2.9_update.csv` files hold another 84 boiling-point and 46 vapour-pressure compounds at run ≥ 4, near-disjoint from the ones used here. That takes boiling point from 15 to ~99 and vapour pressure from 4 to ~50 — enough to tell a −6% median from noise, which at present it is not.
2. **Use oxidation potential, logKaw and dipole as individual columns; stop adding all 82.** Section 3 is unambiguous on this.
3. **Stop adding DFT features to the PK arm.** 0% in-domain coverage, no PFAS in the data, and 82 extrapolated columns can only hurt. Those seven endpoints are for benchmarking the platform's general accuracy, not for testing your features.
4. **Authorise the Vreact download** (Zenodo, CC BY 4.0, 1.8 MB). It is the only published model in the project that ships split, weights and environment together, and the OH rate constant is the endpoint where your BDE features have the clearest mechanistic case — which is exactly why it should be settled by a benchmark rather than an argument.
5. **Retrain the DFT models on a wider chemical space** if the goal is to use them beyond PFAS. The 0–8% coverage on drug-like compounds is the ceiling on everything in section 3.

---

## Files

- `notebooks/01..15` — executed, outputs embedded. `14` is written but not run.
- `results/CROSS_ENDPOINT_SUMMARY.csv` — every endpoint × subset × section.
- `results/APPLICABILITY_DOMAIN.csv` — the table in section 3.
- `results/REPRODUCTION.csv` — the table in section 2.
- `results/<endpoint>_ablation.csv` — the 13-configuration ablation, per endpoint.
- `results/ABLATION_ALL.csv` / `ABLATION_SUMMARY.txt` — the cross-endpoint synthesis in section 3.
- `results/<endpoint>_results.csv` — all configurations per endpoint, sections A/B/C.
