"""Round 25b: run every remaining route to a conclusion.

Ordered so the most decisive questions are answered first, in case it is
interrupted:

 1. noise   on boiling point and melting point - the one endpoint where
            per-bond BDE clearly helps and the one where it clearly hurts.
            Answers "would a better / more-trained BDE model change this?"
 2. nodebde everywhere with a PFAS cell - completes the original ask
            (BDE as edge AND node features).
 3. curve   on BP and MP - do the features substitute for endpoint data?
 4. perfeat everywhere - which single model output helps inside the GNN.

Serial by design: featurisation is CPU-bound and training feeds the GPU from
CPU workers, so concurrency starves the dataloader.
"""
import os, sys, json, time, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe"
RES = os.path.join(HERE, "results")

# endpoints that actually have a PFAS cell worth scoring
PFAS_EPS = ["boiling_point", "melting_point", "vapour_pressure",
            "fraction_unbound", "thyroid_in_vitro", "radiative_efficiency",
            "water_solubility"]

JOBS = []
for ep in ["boiling_point", "melting_point"]:
    JOBS.append((f"noise_{ep}", ["probe_routes.py", "noise", ep, "--seeds", "3"]))
for ep in PFAS_EPS:
    JOBS.append((f"nodebde_{ep}", ["probe_routes.py", "nodebde", ep, "--seeds", "3"]))
for ep in ["boiling_point", "melting_point"]:
    JOBS.append((f"curve_{ep}", ["probe_routes.py", "curve", ep, "--seeds", "3"]))
for ep in ["vapour_pressure", "fraction_unbound", "thyroid_in_vitro",
           "radiative_efficiency"]:
    JOBS.append((f"noise_{ep}", ["probe_routes.py", "noise", ep, "--seeds", "3"]))
for ep in PFAS_EPS:
    JOBS.append((f"perfeat_{ep}", ["probe_routes.py", "perfeat", ep, "--seeds", "3"]))


def wait_for(names, limit=36000):
    """Block until no python process is running any of these scripts."""
    t0 = time.time()
    while time.time() - t0 < limit:
        out = subprocess.run(
            ["powershell.exe", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Select-Object -ExpandProperty CommandLine"],
            capture_output=True, text=True).stdout or ""
        if not any(n in out for n in names):
            return True
        time.sleep(30)
    return False


def main():
    if "--wait" in sys.argv:
        print("waiting for the endpoint chain to finish...", flush=True)
        ok = wait_for(["run_all_gnn.py", "chain.py"])
        print("chain clear" if ok else "wait timed out; starting anyway", flush=True)

    state_p = os.path.join(RES, "_campaign.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    for name, args in JOBS:
        if state.get(name, {}).get("ok"):
            print(f"== skip {name}", flush=True)
            continue
        log = os.path.join(RES, f"_log_{name}.txt")
        print(f"== {name}", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run([PY, "-u"] + args, cwd=HERE,
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        state[name] = dict(ok=(rc == 0), rc=rc, secs=round(time.time() - t0, 1))
        json.dump(state, open(state_p, "w"), indent=2)
        print(f"   rc={rc} {time.time()-t0:.0f}s", flush=True)
    print("\ncampaign complete", flush=True)


if __name__ == "__main__":
    main()
