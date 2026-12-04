$d = 'C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\claude_overnight'
foreach ($f in '_probe_schemas.py', '_check_nb.py', '_new_findings.py', '_wd_cleanup.ps1', '_wd_test.py') {
  $p = Join-Path $d $f
  if (Test-Path $p) { Remove-Item $p -Force; Write-Output ("removed " + $f) }
}
Write-Output "--- claude_overnight contents ---"
Get-ChildItem $d -File | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize
Write-Output "--- notebooks ---"
Get-ChildItem (Join-Path $d 'notebooks') -File | Measure-Object -Property Length -Sum |
  Select-Object Count, @{n = 'TotalMB'; e = { [math]::Round($_.Sum / 1MB, 1) } } | Format-Table -AutoSize
