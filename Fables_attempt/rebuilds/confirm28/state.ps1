nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Select-Object ProcessId, @{n='CL'; e={ $_.CommandLine.Substring(0, [Math]::Min(120, $_.CommandLine.Length)) }} |
  Format-Table -Wrap -AutoSize
Get-Process | Sort-Object CPU -Descending | Select-Object -First 8 Name, CPU, Id | Format-Table -AutoSize
