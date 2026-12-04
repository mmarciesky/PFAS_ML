# Restart the GNN worker alone, with enough CPU to actually feed the GPU.
#
# 2026-12-03: with two classical workers plus Nate's own pm7_proof sweep the box
# sat at 98% CPU and the GNN worker, at Idle priority, accumulated 157 s of CPU
# in ten minutes -- one fit. These graphs are small, so GNN training here is
# bound by CPU-side batching, not by the card: starving the feeder idles the
# RTX 5080. It runs at BelowNormal (still below Nate's sweep, which is Normal)
# and the classical side drops to one worker.
$py   = "C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe"
$root = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
$logs = Join-Path $root "campaign26\logs"
$env:OMP_NUM_THREADS = "3"
$env:MKL_NUM_THREADS = "3"
$p = Start-Process -FilePath $py `
      -ArgumentList "campaign26\run_gnn.py --minprio 2 --maxprio 3 --seeds 42,43,44,47,48,49" `
      -WorkingDirectory $root `
      -RedirectStandardOutput (Join-Path $logs "gnn2.log") `
      -RedirectStandardError  (Join-Path $logs "gnn2.err") `
      -PassThru -WindowStyle Hidden
try { $p.PriorityClass = "BelowNormal" } catch { }
Write-Output ("gnn worker -> pid {0} (BelowNormal)" -f $p.Id)
