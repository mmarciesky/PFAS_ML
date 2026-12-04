# Search-27 status: which result files exist, and the tail of every live log.
$h = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\search27"
Write-Output "--- results ---"
Get-ChildItem (Join-Path $h "results") -Filter *.csv -ErrorAction SilentlyContinue |
  Sort-Object Name | ForEach-Object { "{0,-44} {1,8} bytes  {2}" -f $_.Name, $_.Length, $_.LastWriteTime.ToString("HH:mm:ss") }
Write-Output "--- log tails ---"
Get-ChildItem (Join-Path $h "logs") -Filter *.log -ErrorAction SilentlyContinue |
  Sort-Object Name | ForEach-Object {
    Write-Output ("== " + $_.Name)
    Get-Content $_.FullName -Tail 3
  }
Write-Output "--- errors (non-empty .err) ---"
Get-ChildItem (Join-Path $h "logs") -Filter *.err -ErrorAction SilentlyContinue |
  Where-Object { $_.Length -gt 0 } | ForEach-Object {
    Write-Output ("== " + $_.Name); Get-Content $_.FullName -Tail 8 }
Write-Output "--- my python processes ---"
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like "*search27*" } |
  ForEach-Object { "{0}  {1}" -f $_.ProcessId, ($_.CommandLine -replace '.*search27', 'search27') }
Write-Output ("cpu% " + [math]::Round((Get-Counter '\Processor(_Total)\% Processor Time').CounterSamples.CookedValue,1))
