"""After the campaign, run the six Fang PK endpoints (now that the MPNN/ path
is staged) and re-summarise. These have ZERO PFAS in their test sets, so they
speak only to general-chemistry utility, not to the PFAS question."""
import subprocess, sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe"
sys.path.insert(0, HERE)
from campaign import wait_for

print("waiting for the campaign to finish...", flush=True)
wait_for(["campaign.py", "probe_routes.py"])
print("campaign clear; running PK endpoints", flush=True)
for args in (["run_all_gnn.py", "scratch"],
             ["run_all_gnn.py", "transfer"],
             ["gnn_summary.py"]):
    log = os.path.join(HERE, "results", f"_log_pk_{args[0].split('.')[0]}_{args[-1]}.txt")
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run([PY, "-u"] + args, cwd=HERE,
                            stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"  {args} rc={rc}", flush=True)
print("queue_pk done", flush=True)
