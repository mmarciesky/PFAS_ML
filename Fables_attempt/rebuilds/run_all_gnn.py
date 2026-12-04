"""Run the GNN arm matrix across every Tier-1 endpoint, then transfer arms.

Ordered most-informative first, so a run that gets interrupted has still
answered the question that matters. BP and VP are first because they are the
only two endpoints where the scalar DFT features showed any PFAS signal in the
previous round - if per-bond BDE helps anywhere, it should help there.

Skips an endpoint whose shipped split has no usable test set, and skips any
(endpoint, suffix) pair whose results csv already exists, so the script is
restartable.
"""
import os, sys, json, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "lib"))

import gnn_run as GR

RES = os.path.join(HERE, "results")
PRE = os.path.join(HERE, "pretrained")

# (key, seeds) - fewer seeds for the big ones, more for the small noisy ones
ORDER = [
    ("boiling_point", 5),
    ("vapour_pressure", 5),
    ("melting_point", 3),
    ("water_solubility", 3),
    ("thyroid_in_vitro", 5),
    ("radiative_efficiency", 5),
    ("acute_oral_ld50", 3),
    ("fraction_unbound", 5),
    ("hlm_clearance", 3),
    ("rlm_clearance", 3),
    ("ppb_human", 3),
    ("ppb_rat", 3),
    ("mdr1_efflux", 3),
    ("solubility_ph68", 3),
    ("atmospheric_oh_rate", 3),
]


def done(key, sfx=""):
    s = sfx.replace("+", "_").replace("(", "").replace(")", "")
    return os.path.exists(os.path.join(RES, f"{key}_gnn{s}.csv"))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "scratch"
    log = []
    for key, seeds in ORDER:
        jobs = []
        if mode == "scratch":
            jobs.append((GR.ARMS, None, False, ""))
        else:
            # transfer arms: the best scratch arm, re-initialised from a
            # pretrained encoder, fine-tuned and frozen
            for stem in ("patents_bde", "patents", "bde"):
                p = os.path.join(PRE, f"{stem}_encoder.pt")
                if not os.path.exists(p):
                    continue
                jobs.append((["gnn+bde", "gnn"], p, False, f"+pre({stem})"))
                jobs.append((["gnn+bde"], p, True, f"+pre({stem},frozen)"))

        for arms, init, freeze, sfx in jobs:
            if done(key, sfx):
                print(f"-- skip {key}{sfx} (already done)", flush=True)
                continue
            t0 = time.time()
            try:
                r = GR.run(key, arms, seeds, epochs=300, hidden=128, layers=4,
                           batch=64, init=init, freeze=freeze, suffix=sfx)
                ok = r is not None
            except Exception as e:
                traceback.print_exc()
                ok = False
            log.append(dict(endpoint=key, suffix=sfx, ok=bool(ok),
                            secs=round(time.time() - t0, 1)))
            json.dump(log, open(os.path.join(RES, f"_gnn_runlog_{mode}.json"), "w"),
                      indent=2)
            print(f"-- {key}{sfx}: {'ok' if ok else 'FAILED/SKIPPED'} "
                  f"in {time.time()-t0:.0f}s", flush=True)
    print("\nall done")


if __name__ == "__main__":
    main()
