$wd = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\gpu_watchdog.ps1"
$p = Start-Process powershell.exe -ArgumentList @("-ExecutionPolicy","Bypass","-File",$wd) -PassThru -WindowStyle Hidden
Write-Output ("watchdog pid " + $p.Id)
Start-Sleep -Seconds 55
# are my training processes still running (not left suspended-and-dead)?
$pats = @("campaign.py","probe_routes.py","queue_pk.py")
$mine = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $cl = $_.CommandLine; ($pats | Where-Object { $cl -like "*$_*" }).Count -gt 0 }
foreach ($m in $mine) {
  $pr = Get-Process -Id $m.ProcessId -ErrorAction SilentlyContinue
  if ($pr) {
    Write-Output ("alive PID " + $m.ProcessId + "  cpu=" + [math]::Round($pr.CPU,1) + "s  prio=" + $pr.PriorityClass)
  }
}
Write-Output "--- watchdog log ---"
$log = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\results\_watchdog.log"
if (Test-Path $log) { Get-Content $log -Tail 12 } else { Write-Output "no log yet" }
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
Write-Output "test watchdog stopped"
