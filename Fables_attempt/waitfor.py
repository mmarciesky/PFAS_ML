import sys, time, subprocess
pid = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 540
t0 = time.time()
while time.time() - t0 < limit:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                         capture_output=True, text=True).stdout
    if pid not in out:
        print(f"PID {pid} finished after {time.time()-t0:.0f}s", flush=True)
        break
    print(f"  ...{time.time()-t0:.0f}s still running", flush=True)
    time.sleep(30)
else:
    print(f"still running at {limit}s", flush=True)
