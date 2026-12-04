"""Run the baseline across every endpoint, smallest first, and keep going.

Smallest first for a practical reason: if something is wrong with the setup it
shows up in minutes rather than after the first big endpoint has eaten an hour
of GPU. It also means useful results exist early.

Resumable. An endpoint whose result CSV already exists is skipped, so the queue
can be stopped and restarted without losing work.

Writes baseline/results/_runlog.json after every endpoint.
"""
import os
import sys
import json
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lib"))

import run_baseline as RB

RES = RB.RES
LOG = os.path.join(RES, "_runlog.json")

# Roughly ascending by dataset size, so failures surface cheaply.
ORDER = [
    "radiative_efficiency",
    "ppb_rat",
    "ppb_human",
    "solubility_ph68",
    "mdr1_efflux",
    "vapour_pressure",
    "rlm_clearance",
    "hlm_clearance",
    "fraction_unbound",
    "water_solubility",
    "boiling_point",
    "melting_point",
    "acute_oral_ld50",
]


def main():
    only = sys.argv[1:] or None
    log = json.load(open(LOG)) if os.path.exists(LOG) else []
    done = {e["endpoint"] for e in log if e.get("ok")}

    for key in (only or ORDER):
        out = os.path.join(RES, "%s_baseline.csv" % key)
        if os.path.exists(out) or key in done:
            print("-- skip %s (already done)" % key, flush=True)
            continue
        t0 = time.time()
        ok, err = False, None
        try:
            r = RB.run_endpoint(key)
            ok = r is not None
        except Exception as e:
            err = "%s: %s" % (type(e).__name__, e)
            traceback.print_exc()
        log = [e for e in log if e.get("endpoint") != key]
        log.append(dict(endpoint=key, ok=bool(ok), error=err,
                        secs=round(time.time() - t0, 1),
                        finished=time.strftime("%Y-%m-%d %H:%M:%S")))
        json.dump(log, open(LOG, "w"), indent=2)
        print("-- %s: %s in %.0fs" % (key, "ok" if ok else "FAILED", time.time() - t0),
              flush=True)

    print("\nqueue finished", flush=True)


if __name__ == "__main__":
    main()
