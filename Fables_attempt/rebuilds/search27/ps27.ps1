Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like '*search27*' } |
  ForEach-Object { "{0}  {1}" -f $_.ProcessId, $_.CommandLine }
