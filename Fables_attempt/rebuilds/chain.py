"""Sequence the remaining round-25 work, one job at a time.

Deliberately serial: the featurisation steps are CPU-bound and the training
steps feed the GPU from CPU workers, so running them concurrently starves the
dataloader - measured earlier in this round, where a pretraining job launched
alongside a training job slowed both.

Each job logs to results/_log_<name>.txt and the chain records outcomes in
results/_chain.json, so it is restartable and inspectable mid-flight.
"""
import os, sys, json, time, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe"
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

# Scratch arms first: they are the primary deliverable and they answer the
# per-bond-vs-aggregated question. Pretraining and transfer are the extension,
# and they are no use if the scratch baseline is not in hand.
JOBS = [
    ("gnn_scratch",     ["run_all_gnn.py", "scratch"]),
    ("summary_scratch", ["gnn_summary.py"]),
    ("pre_patents_bde", ["pretrain.py", "--corpus", "patents", "--with-bde",
                         "--n-max", "40000", "--epochs", "60"]),
    ("pre_patents",     ["pretrain.py", "--corpus", "patents",
                         "--n-max", "40000", "--epochs", "60"]),
    ("pre_bde",         ["pretrain.py", "--corpus", "bde",
                         "--n-max", "30000", "--epochs", "60"]),
    ("gnn_transfer",    ["run_all_gnn.py", "transfer"]),
    ("summary",         ["gnn_summary.py"]),
]


def main():
    only = sys.argv[1:] or None
    state_p = os.path.join(RES, "_chain.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}

    for name, args in JOBS:
        if only and name not in only:
            continue
        if state.get(name, {}).get("ok"):
            print(f"== skip {name} (done)", flush=True)
            continue
        log = os.path.join(RES, f"_log_{name}.txt")
        print(f"== {name}  ->  {os.path.basename(log)}", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run([PY, "-u"] + args, cwd=HERE,
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        state[name] = dict(ok=(rc == 0), rc=rc, secs=round(time.time() - t0, 1))
        json.dump(state, open(state_p, "w"), indent=2)
        print(f"   rc={rc}  {time.time()-t0:.0f}s", flush=True)
        if rc != 0:
            print(f"   {name} failed - see {log}; continuing with the next job",
                  flush=True)
    print("\nchain complete", flush=True)


if __name__ == "__main__":
    main()
