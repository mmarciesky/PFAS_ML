Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like "*runrest.py*" -or $_.CommandLine -like "*chain.py*" -or $_.CommandLine -like "*pretrain.py*" -or $_.CommandLine -like "*run_all_gnn*" } |
  ForEach-Object {
    Write-Output ("stopping " + $_.ProcessId + " :: " + $_.CommandLine)
    Stop-Process -Id $_.ProcessId -Force
  }
Write-Output "--- still alive ---"
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like "*rebuilds*" } |
  ForEach-Object { Write-Output ("PID " + $_.ProcessId + " :: " + $_.CommandLine) }
