Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like '*confirm28\run28.py*' } |
  Select-Object ProcessId, @{n='ep'; e={ ($_.CommandLine -split '--endpoint ')[1].Split(' ')[0] }} |
  Format-Table -AutoSize
