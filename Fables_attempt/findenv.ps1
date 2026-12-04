$roots = @("C:\Users\nateb","C:\ProgramData","C:\")
foreach ($r in $roots) {
  Get-ChildItem -Path $r -Filter "PFAS_Predict" -Directory -Recurse -ErrorAction SilentlyContinue -Depth 4 | ForEach-Object { Write-Output ("FOUND " + $_.FullName) }
}
foreach ($n in @("anaconda3","miniconda3","mambaforge","miniforge3")) {
  foreach ($p in @("C:\Users\nateb\$n","C:\ProgramData\$n","C:\$n")) {
    if (Test-Path $p) { Write-Output ("CONDA " + $p) }
  }
}
