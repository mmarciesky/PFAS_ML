Get-ChildItem -Path "C:\Users\nateb\Documents\ML" -Filter "*BDE*" -Recurse -ErrorAction SilentlyContinue -Depth 3 |
  Where-Object { -not $_.PSIsContainer -and $_.FullName -notmatch 'Toxicology_Model\\DNN' } |
  ForEach-Object { Write-Output ([string]([math]::Round($_.Length/1KB)) + " KB  " + $_.FullName) }
