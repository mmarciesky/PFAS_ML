"""Wait for the in-flight boiling-point run to exit, then summarise and run the chain."""
import subprocess, sys, time, os

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe"
WAIT_PID = sys.argv[1] if len(sys.argv) > 1 else None

if WAIT_PID:
    t0 = time.time()
    while time.time() - t0 < 3600:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {WAIT_PID}"],
                             capture_output=True, text=True).stdout
        if WAIT_PID not in out:
            print(f"BP run (pid {WAIT_PID}) exited after {time.time()-t0:.0f}s",
                  flush=True)
            break
        time.sleep(20)
    else:
        print("timed out waiting for the BP run; continuing anyway", flush=True)

print("=== interim summary ===", flush=True)
subprocess.run([PY, "-u", "gnn_summary.py"], cwd=HERE)

print("\n=== chain ===", flush=True)
subprocess.run([PY, "-u", "chain.py"], cwd=HERE)
print("runrest done", flush=True)
