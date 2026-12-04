"""One-shot progress report for round 25. Reads only from disk; changes nothing."""
import os, sys, json, glob, subprocess, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
print("ROUND 25 STATUS  ", datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
print("=" * 70)

# what is running right now
try:
    out = subprocess.run(
        ["powershell.exe", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         "Select-Object -ExpandProperty CommandLine"],
        capture_output=True, text=True, timeout=60).stdout or ""
except Exception:
    out = ""
live = [l.strip() for l in out.splitlines()
        if any(k in l for k in ("campaign.py", "probe_routes.py", "chain.py",
                                "run_all_gnn.py", "queue_pk.py", "pretrain.py"))]
print("\nRUNNING NOW:" if live else "\nRUNNING NOW: nothing")
for l in live:
    print("  ", l[-110:])

# job state files
for f, label in [("_campaign.json", "campaign"), ("_chain.json", "chain")]:
    p = os.path.join(RES, f)
    if not os.path.exists(p):
        continue
    st = json.load(open(p))
    done = sum(1 for v in st.values() if v.get("ok"))
    print(f"\n{label}: {done}/{len(st)} jobs ok")
    for k, v in st.items():
        if not v.get("ok"):
            print(f"   FAILED {k} rc={v.get('rc')}")

# campaign jobs still outstanding
try:
    sys.path.insert(0, HERE)
    from campaign import JOBS
    st = {}
    p = os.path.join(RES, "_campaign.json")
    if os.path.exists(p):
        st = json.load(open(p))
    todo = [n for n, _ in JOBS if not st.get(n, {}).get("ok")]
    print(f"\ncampaign queue: {len(JOBS)-len(todo)}/{len(JOBS)} done; "
          f"next up: {', '.join(todo[:4]) if todo else 'none'}")
except Exception as e:
    print("\n(could not read campaign queue:", e, ")")

# result files by route
print("\nRESULT FILES")
for pat, label in [("*_gnn.csv", "arm matrix (scratch)"),
                   ("*_gnn_pre*.csv", "transfer arms"),
                   ("*_noise.csv", "noise sensitivity"),
                   ("*_nodebde.csv", "node-level BDE"),
                   ("*_curve.csv", "learning curves"),
                   ("*_perfeat.csv", "per-feature ablation")]:
    fs = sorted(glob.glob(os.path.join(RES, pat)))
    eps = sorted({os.path.basename(f).split("_gnn")[0].split("_noise")[0]
                  .split("_nodebde")[0].split("_curve")[0].split("_perfeat")[0]
                  for f in fs})
    print(f"  {label:24s} {len(fs):3d} files  {', '.join(eps) if eps else '-'}")

# headline numbers if the summary exists
s = os.path.join(RES, "GNN_SUMMARY.txt")
if os.path.exists(s):
    txt = open(s, encoding="utf-8").read().splitlines()
    print("\nHEADLINE (per-bond vs aggregated BDE):")
    grab = False
    for l in txt:
        if l.startswith("Q1"):
            grab = True
        elif l.startswith("===") and grab and "Q1" not in l:
            pass
        if grab and ("median" in l or "run>=4" in l):
            print("  ", l.strip())
        if grab and l.startswith("Q2"):
            break
print("\n" + "=" * 70)
