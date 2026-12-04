# Suspend the round-25 training jobs whenever ComfyUI is ACTUALLY generating,
# resume when it stops. Checks every 15 s.
#
# Idle CPU priority already keeps the machine responsive, but CUDA does not
# respect process priority - kernels just queue. Suspending is the only way to
# guarantee a generation gets the whole GPU.
#
# ---------------------------------------------------------------------------
# 2026-12-03 REWRITE. Read this before touching the thresholds.
#
# THE BUG THIS FIXES. The old script computed
#     $others = (device memory.used) - (sum of MY processes' used_memory)
# and suspended when $others exceeded a limit. On this GPU that subtraction
# ALWAYS EVALUATED TO ZERO:
#
#     nvidia-smi --query-compute-apps=pid,used_memory
#     3140, ...ComfyUI...python.exe, [N/A]      <-- every row is [N/A]
#
# A GeForce card under the Windows WDDM driver model cannot report per-process
# GPU memory. The old guard `if ($v -match '^\d+$')` silently skipped every
# [N/A] row, so $myVram stayed 0 and $others was the WHOLE DEVICE TOTAL -
# our own training job included. The watchdog was therefore suspending
# training because training was using the GPU. That is the single cause of
# both faults seen overnight:
#   - "others using 7708 MB, util 3%" with no third party on the card at all
#     (that 7708 MB was our own trainer + desktop), and
#   - suspend/resume flapping every 15-30 s on UTIL_LIMIT, because device-wide
#     utilisation is ~57% while we train and ~2% the instant we are suspended.
#
# WHAT IS ACTUALLY MEASURABLE HERE. Only device-level numbers: total
# memory.used and device-wide utilization.gpu. Per-process attribution is not
# available at any price, and --query-compute-apps lists ~30 desktop apps
# (explorer, Chrome, Spotify, Ableton), so "is a foreign process present" is
# not a usable signal either. Note also that suspending a CUDA process does
# NOT free its VRAM, so our footprint stays resident while suspended.
#
# THE RULE, and why it is safe:
#   - SUSPEND only on device total crossing SUSPEND_TOTAL_MB. Measured states:
#       our training + desktop, no Comfy ........  7.7 - 8.1 GB
#       our training + Comfy resting ............  ~9.2 GB
#       our training + Comfy GENERATING ......... 13.9 - 15.6 GB
#     11500 MB sits cleanly above everything that is not a generation.
#   - NEVER suspend on utilisation. While we are running, utilisation is
#     mostly ours, so it cannot distinguish us from anyone else. This is what
#     caused the flapping.
#   - Utilisation IS trustworthy while we are suspended (ours is then ~0), so
#     it is used only as a RESUME guard: stay suspended while the card is
#     still busy, even if memory has dropped.
#   - Resume needs RESUME_CONFIRM consecutive calm polls, so we do not resume
#     into the gap between two queued generations.
#
# TUNING. Every poll is logged at LOG_EVERY intervals with the raw readings,
# so these thresholds can be re-derived from real data rather than guessed.
# If generations smaller than ~3 GB need to be caught, the better upgrade is a
# rolling-baseline rule (suspend when total exceeds the running minimum by
# >5 GB) rather than lowering SUSPEND_TOTAL_MB, which would re-introduce the
# original bug of suspending for our own training.
# ---------------------------------------------------------------------------

param(
  [switch]$DryRun,        # report readings and decisions, suspend nothing
  [int]$Seconds = 15,
  # Overridable so the suspend/resume path can be exercised without waiting
  # for a real generation, and so thresholds can be retuned from the
  # heartbeat log without editing this file. Defaults below are the real ones.
  [int]$SuspendMB = 0,
  [int]$ResumeMB = 0,
  [int]$ResumeUtil = 0
)

Add-Type -Namespace Win -Name Proc -MemberDefinition @"
[DllImport("ntdll.dll")] public static extern int NtSuspendProcess(IntPtr h);
[DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h);
"@

# Launchers AND the workers that actually hold CUDA. gnn_run.py and
# gnn_summary.py were missing from this list, so some workers were never
# suspended even when the watchdog believed training was paused.
$pats = @("campaign.py","probe_routes.py","chain.py","run_all_gnn.py",
          "queue_pk.py","pretrain.py","gnn_run.py","gnn_summary.py",
          "best_models.py",
          # 2026-12-03: the baseline re-run. Without these the watchdog starts,
          # sees no jobs it recognises and exits immediately, leaving the
          # training to fight ComfyUI for the card.
          "queue_baseline.py","run_baseline.py",
          # 2026-12-03: campaign 26 (cluster-out / leave-one-subclass-out, and
          # the multi-seeded independent tier). run_gnn.py is the only one of
          # these that holds CUDA; run_classical.py and queue26.py are CPU-only
          # and are listed so the watchdog does not exit believing there are no
          # jobs, and so a CPU worker is paused alongside the GPU one rather
          # than racing ahead of it.
          "run_gnn.py","run_classical.py","queue26.py",
          # 2026-12-04: search 27 (breadth-first model/feature/transfer search).
          # stage1_gnn.py and stage2_gnn.py hold CUDA; stage1.py and stage2.py
          # are CPU-only and listed so the watchdog does not exit believing
          # there are no jobs.
          "stage1.py","stage2.py","stage1_gnn.py","stage2_gnn.py")

$SUSPEND_TOTAL_MB = 11500   # device total above this => a generation is running
$RESUME_TOTAL_MB  = 9500    # and below this (plus calm util) => release
$RESUME_UTIL      = 25      # only consulted while suspended
$RESUME_CONFIRM   = 2       # consecutive calm polls before resuming
$LOG_EVERY        = 40      # heartbeat: log raw readings every N polls (~10 min)

if ($SuspendMB  -gt 0) { $SUSPEND_TOTAL_MB = $SuspendMB }
if ($ResumeMB   -gt 0) { $RESUME_TOTAL_MB  = $ResumeMB }
if ($ResumeUtil -gt 0) { $RESUME_UTIL      = $ResumeUtil }

$suspended = $false
$calm = 0
$poll = 0
$log = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\results\_watchdog.log"

function Say($m) {
  $line = ((Get-Date).ToString("HH:mm:ss") + "  " + $m)
  Write-Output $line
  Add-Content -Path $log -Value $line
}

# Our processes: anything python.exe whose command line matches $pats, PLUS
# every descendant of those, so a worker spawned by a launcher is treated as
# ours (and gets suspended) even if its script name is not listed above.
function Mine {
  $all = Get-CimInstance Win32_Process -Filter "Name='python.exe' or Name='pythonw.exe'"
  $seed = $all | Where-Object {
    $cl = $_.CommandLine
    $cl -and ($pats | Where-Object { $cl -like "*$_*" }).Count -gt 0
  }
  $ids = [System.Collections.Generic.HashSet[int]]::new()
  foreach ($p in $seed) { [void]$ids.Add([int]$p.ProcessId) }
  # walk down the tree until it stops growing
  for ($i = 0; $i -lt 8; $i++) {
    $before = $ids.Count
    foreach ($p in $all) {
      if ($ids.Contains([int]$p.ParentProcessId)) { [void]$ids.Add([int]$p.ProcessId) }
    }
    if ($ids.Count -eq $before) { break }
  }
  return $ids
}

function Readings {
  $used = -1; $util = -1
  try {
    $q = (& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) -split ","
    $used = [int]$q[0].Trim(); $util = [int]$q[1].Trim()
  } catch { }
  return @{ used = $used; util = $util }
}

function SuspendAll($ids) {
  # deepest last is fine; NtSuspendProcess is per-process and order-independent
  foreach ($id in $ids) {
    try { [Win.Proc]::NtSuspendProcess((Get-Process -Id $id -ErrorAction Stop).Handle) | Out-Null } catch { }
  }
}

function ResumeAll($ids) {
  foreach ($id in $ids) {
    try { [Win.Proc]::NtResumeProcess((Get-Process -Id $id -ErrorAction Stop).Handle) | Out-Null } catch { }
  }
}

if ($DryRun) {
  Say "DRY RUN - reporting only, nothing will be suspended (suspend>$SUSPEND_TOTAL_MB MB, resume<$RESUME_TOTAL_MB MB and util<$RESUME_UTIL%)"
  for ($i = 0; $i -lt 8; $i++) {
    $r = Readings
    $ids = Mine
    $verdict = if ($r.used -gt $SUSPEND_TOTAL_MB) { "WOULD SUSPEND" } else { "would leave running" }
    Say ("dry: total " + $r.used + " MB, util " + $r.util + "%, my procs " + $ids.Count + " -> " + $verdict)
    Start-Sleep -Seconds 5
  }
  Say "DRY RUN complete"
  return
}

Say "watchdog started (suspend when device total >$SUSPEND_TOTAL_MB MB; resume <$RESUME_TOTAL_MB MB and util <$RESUME_UTIL% x$RESUME_CONFIRM; utilisation never triggers a suspend)"

# Safety: if this watchdog is killed while the jobs are suspended they would
# stay frozen forever. Always resume on the way out.
try {

while ($true) {
  $ids = Mine
  if ($ids.Count -eq 0) { Say "no jobs left; watchdog exiting"; break }

  $r = Readings
  $used = $r.used; $util = $r.util
  $poll++

  if ($used -lt 0) {
    # nvidia-smi failed. Do nothing rather than act on a bad reading.
    Say "WARNING nvidia-smi unreadable; no action this poll"
    Start-Sleep -Seconds $Seconds
    continue
  }

  if (-not $suspended) {
    # Suspend ONLY on device total. Utilisation is not used here on purpose:
    # while we are running it is mostly our own and cannot identify a third
    # party. See the header.
    if ($used -gt $SUSPEND_TOTAL_MB) {
      SuspendAll $ids
      $suspended = $true
      $calm = 0
      Say ("SUSPENDED training - device total " + $used + " MB (>" + $SUSPEND_TOTAL_MB + "), util " + $util + "% - generation detected, " + $ids.Count + " procs")
    }
  }
  else {
    # Suspended: our utilisation is ~0 now, so util is a trustworthy read on
    # whoever else is using the card. Require both calm memory and calm util.
    if (($used -lt $RESUME_TOTAL_MB) -and ($util -lt $RESUME_UTIL)) {
      $calm++
      if ($calm -ge $RESUME_CONFIRM) {
        ResumeAll $ids
        $suspended = $false
        $calm = 0
        Say ("resumed training - device total " + $used + " MB, util " + $util + "% calm for " + $RESUME_CONFIRM + " polls, " + $ids.Count + " procs")
      }
    } else {
      $calm = 0
    }
  }

  if (($poll % $LOG_EVERY) -eq 0) {
    $state = if ($suspended) { "suspended" } else { "running" }
    Say ("heartbeat - " + $state + ", device total " + $used + " MB, util " + $util + "%, my procs " + $ids.Count)
  }

  Start-Sleep -Seconds $Seconds
}

}
finally {
  if ($suspended) {
    ResumeAll (Mine)
    Say "watchdog exiting - RESUMED training so nothing is left frozen"
  } else {
    Say "watchdog exiting - training was not suspended"
  }
}
