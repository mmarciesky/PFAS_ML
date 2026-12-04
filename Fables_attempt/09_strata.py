"""
09_strata.py  --  The platform screens BOTH ends. So report both ends.

Correcting step 8. I had treated "PFAS" as long-chain perfluoroalkyl and
concluded the dataset was empty of relevant molecules. Wrong framing. A PFAS
replacement is deliberately less fluorinated -- often one CF3, sometimes one F.
A platform that screens PFAS and their replacements has to work across the
whole fluorination range, so the dataset's single-F and short-chain molecules
are on target, not noise.

What remains true from step 8 is narrower and still useful: long-chain
molecules are SCARCE. That is a coverage problem at one end of the range, not
a wrong endpoint.

A pooled MAE hides this completely. A model fit across 13,000 molecules where
24 are long-chain will optimise for the short end and nobody will notice. So
this script reports every number stratified by fluorination, with the label
spread and domain coverage per stratum.

Writes reports/09_strata.txt
"""

import json, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt")
M = pd.read_csv(HERE / "matrix" / "modeling_matrix.csv", low_memory=False)
C = pd.read_csv(HERE / "matrix" / "chain_length.csv")
M = pd.concat([M.reset_index(drop=True), C], axis=1)
COLS = json.loads((HERE / "matrix" / "columns.json").read_text())
IND = COLS["indomain_cols"]

LINES = []
def say(s=""):
    print(s, flush=True)
    LINES.append(str(s))

M["in_partition"] = M["indomain__logKow"] & M["indomain__logKaw"]
M["in_all_six"] = M[IND].all(axis=1)

def strata_table(frame, col, bands, title):
    say(title)
    say(f"  {'stratum':16s} {'n':>6} {'clus':>5} {'y mean':>7} {'y sd':>6} "
        f"{'in part.':>9} {'in all 6':>9}")
    for lo, hi, lab in bands:
        s = frame[(frame[col] >= lo) & (frame[col] <= hi)]
        if len(s) == 0:
            say(f"  {lab:16s} {0:>6}")
            continue
        say(f"  {lab:16s} {len(s):>6} {s['cluster'].nunique():>5} "
            f"{s['y'].mean():>7.3f} {s['y'].std():>6.3f} "
            f"{100*s['in_partition'].mean():>8.1f}% {100*s['in_all_six'].mean():>8.1f}%")
    say()

say("THE WHOLE DATASET BY FLUORINE COUNT")
strata_table(M, "n_F",
             [(0, 0, "no F"), (1, 1, "1 F"), (2, 3, "2-3 F"), (4, 6, "4-6 F"),
              (7, 12, "7-12 F"), (13, 999, "13+ F")],
             "")

say("FLUORINATED MOLECULES ONLY, BY PERFLUORO CHAIN LENGTH")
strata_table(M[M["has_F"]], "pf_chain",
             [(0, 0, "no CF2/CF3"), (1, 1, "chain 1"), (2, 3, "chain 2-3"),
              (4, 6, "chain 4-6"), (7, 99, "chain 7+")],
             "")

say("CANDIDATE SCREENING SPACE  (what the platform would actually be asked about)")
cand = M[M["has_F"]]
say(f"  fluorinated molecules with a label        {len(cand)}")
say(f"  clusters                                  {cand['cluster'].nunique()}")
say(f"  in partition domain                       {int(cand['in_partition'].sum())}")
say(f"  in all six domains                        {int(cand['in_all_six'].sum())}")
say(f"  label spread (sd)                         {cand['y'].std():.3f}")
say()
say("  Split by the two halves of the platform's job:")
rep = cand[cand["pf_chain"] <= 3]
leg = cand[cand["pf_chain"] >= 4]
for lab, s in [("replacement-like (chain 0-3)", rep), ("legacy-like (chain 4+)", leg)]:
    say(f"    {lab:30s} n={len(s):>5}  clusters={s['cluster'].nunique():>4}  "
        f"y sd={s['y'].std():.3f}  in part. domain={int(s['in_partition'].sum()):>4}")
say()

say("WHY A POOLED NUMBER WOULD HIDE THE PROBLEM")
say(f"  the legacy-like end is {100*len(leg)/len(cand):.1f}% of the fluorinated set "
    f"and {100*len(leg)/len(M):.2f}% of everything")
say("  so a pooled loss is set almost entirely by the replacement-like end;")
say("  the legacy end can be arbitrarily bad without moving the headline MAE.")
say()
say("  Minimum detectable effect scales as 1/sqrt(clusters). Relative to the")
say("  replacement-like stratum, the legacy-like stratum's floor is wider by:")
if leg["cluster"].nunique() > 0:
    say(f"      sqrt({rep['cluster'].nunique()} / {leg['cluster'].nunique()}) "
        f"= {np.sqrt(rep['cluster'].nunique()/leg['cluster'].nunique()):.1f}x")
say()

say("WHAT THIS MEANS FOR THE EARLIER RESULT")
say("  Set D (628 molecules, in partition domain) showed a real signal:")
say("  -0.0109 MAE against shuffled features, CI [-0.0186, -0.0035], P=0.998.")
say("  I had discounted it as a narrow slice. It is not -- it sits in the")
say("  replacement-like space the platform must screen. The signal stands and")
say("  it is on target.")
say()
say("  What does NOT stand is any claim about the legacy-like end. With "
    f"{leg['cluster'].nunique()} clusters")
say("  there it cannot be measured at all on this endpoint.")
say()

(HERE / "reports" / "09_strata.txt").write_text("\n".join(LINES), encoding="utf-8")
say(f"wrote {HERE / 'reports' / '09_strata.txt'}")
