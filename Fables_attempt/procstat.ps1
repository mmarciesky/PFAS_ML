foreach ($id in @(21340, 23920)) {
  $p = Get-Process -Id $id -ErrorAction SilentlyContinue
  if ($p) {
    Write-Output ("PID " + $id + "  CPUsec=" + [math]::Round($p.CPU,1) + "  WS_MB=" + [math]::Round($p.WorkingSet64/1MB))
  } else {
    Write-Output ("PID " + $id + "  NOT RUNNING")
  }
}
$f = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\results\_log_gnn_bp.txt"
Write-Output ("bp log mtime: " + (Get-Item $f).LastWriteTime + "  (now " + (Get-Date) + ")")
