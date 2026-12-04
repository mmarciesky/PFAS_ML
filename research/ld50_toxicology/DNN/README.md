# DNN toxicity model

DNN on Mordred descriptors, LD50 (rat, acute oral), with DFT property features added
for the fluorinated subset. Plan: see the "PFAS LD50 project plan" doc.

## References

- **Feinstein_2021_JCIM_PFAS_transfer_learning.pdf**
  Feinstein et al., J. Chem. Inf. Model. 2021, 61, 5793-5803. "Uncertainty-Informed Deep
  Transfer Learning of Perfluoroalkyl and Polyfluoroalkyl Substance Toxicity."
  THE baseline to reproduce and beat. Same LDToxDB dataset. Their best model was
  DNN-Mordred (R2 0.65), NOT the graph network. Transfer learning = freeze first two
  hidden layers, retrain the rest on 461 PFAS-like; 58 registered PFAS held out entirely.
  Uses no quantum descriptors -- that gap is our contribution.
  Code: github.com/AI4PFAS/AI4PFAS

- **Buterez_2024_NatComm_multifidelity_GNN.pdf**
  Buterez et al., Nature Communications 2024. "Transfer learning with graph neural
  networks for improved molecular property prediction in the multi-fidelity setting."
  This is the published version of the original PM7 -> DFT idea. Read before attempting
  that route again.

## Data files

- **pm7_benchmark_molecules.csv** -- 53 parents for the PM7 noise test. All have DFT BDEs
  in Data/BDE_Table.csv; 51 have all six other properties. Gas for BDEs, +Water for redox
  and the water leg of logKow/logKaw, +OCT for logKow. ~1,020 jobs.

- **ld50_with_dft_properties.csv** -- 281 molecules with ground-truth wB97X-V properties
  AND measured LD50. This is the Step 3 dataset. 222 complete across all six properties.
  NOTE: these 281 are inside the property models' training sets, so use the DFT values
  directly -- never ML-predicted values -- for this set.

- **ld50_fluorinated_domain.csv** -- all 977 fluorinated LD50 molecules with nF,
  fluorination fraction, MW, heavy atoms, CF2/CF3 counts, and nearest-neighbour Tanimoto
  to the 595 DFT training parents. 528 are in domain (<=29 heavy atoms, Tanimoto >=0.35).

## Things that bit us once

- Drop mouse-only records (103 molecules, ALL fluorinated, narrower pLD50 spread).
- MOES = Gadaleta et al. 2019, J. Cheminformatics -- rat, acute oral. Safe to keep.
  Aggregates replicates as median of the first quartile; check for offset vs CATMOS.
- Splits must be scaffold- or cluster-based. PFOA and PFNA differ by one CF2.
