Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like "*pretrain.py*" } |
  ForEach-Object {
    Write-Output ("killing PID " + $_.ProcessId + " :: " + $_.CommandLine)
    Stop-Process -Id $_.ProcessId -Force
  }
Write-Output "--- remaining rebuild python ---"
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like "*gnn_run*" -or $_.CommandLine -like "*pretrain*" } |
  ForEach-Object { Write-Output ("PID " + $_.ProcessId + " :: " + $_.CommandLine) }
