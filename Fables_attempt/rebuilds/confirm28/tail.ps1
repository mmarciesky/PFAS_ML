$logs = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\confirm28\logs"
foreach ($f in Get-ChildItem $logs -Filter *.log) {
  "===== $($f.Name)"
  Get-Content $f.FullName -Tail 6
  $e = $f.FullName -replace '\.log$', '.err'
  if ((Test-Path $e) -and (Get-Item $e).Length -gt 0) { "--- stderr:"; Get-Content $e -Tail 6 }
}
$res = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\confirm28\results"
"===== csvs: " + (Get-ChildItem $res -Filter *.csv -ErrorAction SilentlyContinue).Count
