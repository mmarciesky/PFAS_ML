# Drop every round-25 training/featurisation process to Idle priority so
# ComfyUI, games and interactive work always win the CPU. Also report whether
# ComfyUI is currently up.
$pats = @("campaign.py","probe_routes.py","chain.py","run_all_gnn.py","queue_pk.py","pretrain.py","gnn_run.py")
$mine = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $cl = $_.CommandLine; $pats | Where-Object { $cl -like "*$_*" } }
foreach ($m in $mine) {
  try {
    $p = Get-Process -Id $m.ProcessId -ErrorAction Stop
    $p.PriorityClass = "Idle"
    Write-Output ("idled PID " + $m.ProcessId + "  " + $p.PriorityClass)
  } catch { Write-Output ("could not set PID " + $m.ProcessId + ": " + $_.Exception.Message) }
}
if (-not $mine) { Write-Output "no round-25 python processes found" }

Write-Output "--- ComfyUI / generation processes ---"
$comfy = Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -like "*ComfyUI*" -or $_.CommandLine -like "*comfy*" }
if ($comfy) {
  foreach ($c in $comfy) { Write-Output ("COMFY PID " + $c.ProcessId + " :: " + $c.Name) }
} else { Write-Output "ComfyUI not running right now" }

Write-Output "--- GPU ---"
try {
  & nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
  Write-Output "--- processes on the GPU ---"
  & nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
} catch { Write-Output "nvidia-smi unavailable" }
