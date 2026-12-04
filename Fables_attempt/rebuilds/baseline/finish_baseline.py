"""Wait for the baseline queue, then build the table and rebuild the notebooks.

Launched detached alongside the queue so the whole job completes unattended.
Polls for the queue process rather than being chained to it, so that if the
queue is restarted by hand this still picks up the end of it.

Appends its own section to ROUND25_PROGRESS_LOG.md when finished, so a fresh
chat can see what happened without reading any of this code.
"""
import io
import os
import sys
import json
import time
import subprocess
import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
LOG = os.path.join(ROOT, "ROUND25_PROGRESS_LOG.md")
RUNLOG = os.path.join(HERE, "results", "_runlog.json")

TIMEOUT_S = 5 * 60 * 60     # give up waiting after five hours
POLL_S = 60


def queue_running():
    """True while either worker is still going.

    Both must finish before the table is built: the GPU queue produces the GNN
    rows and the CPU tier refit produces the independent-tier rows, and a table
    built between the two would silently be missing half the comparison.
    """
    try:
        out = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Where-Object { $_.CommandLine -like '*queue_baseline.py*' -or "
             "$_.CommandLine -like '*run_tiers.py*' } | "
             "Measure-Object).Count"],
            capture_output=True, text=True, timeout=60)
        return int((out.stdout or "0").strip() or 0) > 0
    except Exception:
        return False


def run(label, args):
    print("\n>>> %s" % label, flush=True)
    t0 = time.time()
    p = subprocess.run([PY] + args, cwd=ROOT, capture_output=True, text=True)
    tail = "\n".join((p.stdout or "").splitlines()[-25:])
    print(tail, flush=True)
    if p.returncode != 0:
        print("STDERR:\n" + "\n".join((p.stderr or "").splitlines()[-25:]), flush=True)
    print("<<< %s rc=%d in %.0fs" % (label, p.returncode, time.time() - t0), flush=True)
    return p.returncode == 0, tail


def main():
    t0 = time.time()
    # Give the queue a moment to appear if we were launched at the same time.
    time.sleep(20)
    while queue_running() and (time.time() - t0) < TIMEOUT_S:
        time.sleep(POLL_S)
    waited = time.time() - t0
    print("queue no longer running after %.0f s" % waited, flush=True)

    ok_tbl, tbl_tail = run("build_table", [os.path.join("baseline", "build_table.py")])
    ok_nb, nb_tail = run("rebuild notebooks",
                         [os.path.join("claude_overnight", "build_notebooks.py")])

    done, failed = [], []
    if os.path.exists(RUNLOG):
        try:
            for e in json.load(open(RUNLOG)):
                (done if e.get("ok") else failed).append(e)
        except Exception:
            pass

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "", "---", "",
        "## %s - baseline re-run finished (unattended)" % stamp, "",
        "Launched by the 2026-12-03 afternoon session while Nate was away.",
        "",
        "### Endpoints scored",
        "",
        "| endpoint | ok | seconds |",
        "|---|---|---|",
    ]
    for e in done + failed:
        lines.append("| %s | %s | %s |" % (e.get("endpoint"),
                                           "yes" if e.get("ok") else "NO",
                                           e.get("secs")))
    lines += ["",
              "%d succeeded, %d failed." % (len(done), len(failed)), ""]
    if failed:
        lines += ["Failures:", ""]
        for e in failed:
            lines.append("- `%s`: %s" % (e.get("endpoint"), e.get("error")))
        lines.append("")
    lines += [
        "### Artefacts",
        "",
        "- `baseline/BASELINE_TABLE.csv` / `.md` - the comparable table%s"
        % ("" if ok_tbl else "  **(build FAILED, see queue.log)**"),
        "- `baseline/results/<key>_baseline.csv` - every seed, both tracks, three tiers",
        "- `baseline/results/<key>_baseline_preds.npz` - per-seed predictions over the",
        "  FULL test set, plus the leak flag, applicability-domain similarity and",
        "  head-group family for every test molecule",
        "- `baseline/LEAKAGE_CENSUS.csv`, `baseline/TESTSET_MANIFEST.json` - the frozen",
        "  test-set record every scoring step now reads",
        "- `baseline/SPLIT_FEASIBILITY.csv`, `baseline/BUTINA_SUMMARY.csv` - which",
        "  endpoints can support a family holdout, and the cluster structure",
        "- notebooks rebuilt with **Section E - the comparable baseline**%s"
        % ("" if ok_nb else "  **(rebuild FAILED)**"),
        "",
        "### What is NOT done",
        "",
        "- The Butina cluster-out and leave-one-family-out tracks. `lib/protocol.py`",
        "  implements both and `baseline/SPLIT_FEASIBILITY.csv` says where they are",
        "  usable, but no model has been fitted under them yet. That is the next",
        "  campaign, and it is where the DFT features have their real test.",
        "- The classical and independent (`claude_*`) tiers still have no saved",
        "  per-compound predictions, so they are not in the dual-scored table. They",
        "  need a refit, about 7,400 s of CPU, which does not touch the GPU.",
        "- `thyroid_in_vitro` keeps a random 75/25 split. Its published split is a",
        "  PCA-ranked 'by structure' procedure whose scores are in Table S5 of the",
        "  paper's SI, which is NOT in the Zenodo deposit on disk. Downloading that",
        "  is Nate's to authorise. Until then its numbers mean little: n=10 test.",
        "- `atmospheric_oh_rate` still never run; the Zenodo Vreact deposit remains",
        "  unauthorised.",
        "",
    ]
    with io.open(LOG, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("appended completion section to ROUND25_PROGRESS_LOG.md", flush=True)


if __name__ == "__main__":
    main()
