# Launch campaign 26. Resumable: every unit skips itself if its CSV exists, so
# this can be re-run after an interruption and it will pick up where it stopped.
#
# CPU budget note (2026-12-03): Nate's own pm7_proof\run_sweep.py was already
# running at ~60% of the machine when this was launched, so only TWO classical
# workers start, at 3 BLAS threads each, and both at idle priority. The box has
# 8 physical cores. Do not raise this while his sweep is running.
param(
  [int]$Workers = 2,
  [int]$Threads = 3,
  [int]$MaxPrio = 3,
  [string]$Seeds = "42,43,44,47,48,49",
  [switch]$NoGnn
)

$py   = "C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe"
$root = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
$logs = Join-Path $root "campaign26\logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

$env:CLAUDE_THREADS = "$Threads"

for ($w = 0; $w -lt $Workers; $w++) {
  $args = "campaign26\run_classical.py --worker $w --nworkers $Workers --maxprio $MaxPrio --seeds $Seeds"
  $p = Start-Process -FilePath $py -ArgumentList $args -WorkingDirectory $root `
        -RedirectStandardOutput (Join-Path $logs "classical_$w.log") `
        -RedirectStandardError  (Join-Path $logs "classical_$w.err") `
        -PassThru -WindowStyle Hidden
  try { $p.PriorityClass = "Idle" } catch { }
  Write-Output ("classical worker {0} -> pid {1}" -f $w, $p.Id)
}

if (-not $NoGnn) {
  $p = Start-Process -FilePath $py `
        -ArgumentList "campaign26\run_gnn.py --minprio 2 --maxprio 3 --seeds $Seeds" `
        -WorkingDirectory $root `
        -RedirectStandardOutput (Join-Path $logs "gnn.log") `
        -RedirectStandardError  (Join-Path $logs "gnn.err") `
        -PassThru -WindowStyle Hidden
  try { $p.PriorityClass = "Idle" } catch { }
  Write-Output ("gnn worker -> pid {0}" -f $p.Id)

  $wd = Start-Process -FilePath "powershell.exe" `
        -ArgumentList "-ExecutionPolicy Bypass -File `"$root\gpu_watchdog.ps1`"" `
        -WorkingDirectory $root `
        -RedirectStandardOutput (Join-Path $logs "watchdog.log") `
        -RedirectStandardError  (Join-Path $logs "watchdog.err") `
        -PassThru -WindowStyle Hidden
  Write-Output ("gpu watchdog -> pid {0}" -f $wd.Id)
}
