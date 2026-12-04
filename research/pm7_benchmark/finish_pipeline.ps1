$ErrorActionPreference = "Continue"
$py  = "C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe"
$dir = "C:\Users\nateb\Documents\ML\pm7_proof"
Set-Location $dir
$log = Join-Path $dir "finish_log.txt"
"START $(Get-Date -Format 'HH:mm:ss')" | Out-File $log -Encoding utf8

# wait for the sweep to finish writing sweep_raw.csv
$deadline = (Get-Date).AddMinutes(120)
while ((Get-Date) -lt $deadline) {
    $p = Get-Process -Id 29728 -ErrorAction SilentlyContinue
    if (-not $p) { break }
    Start-Sleep -Seconds 20
}
"sweep process gone $(Get-Date -Format 'HH:mm:ss')" | Out-File $log -Append -Encoding utf8
Start-Sleep -Seconds 10

if (-not (Test-Path (Join-Path $dir "sweep_raw.csv"))) {
    "ERROR: sweep_raw.csv absent" | Out-File $log -Append -Encoding utf8
    exit 1
}

& $py thresholds.py   2>&1 | Out-File (Join-Path $dir "thresholds_out.txt") -Encoding utf8
"thresholds done $(Get-Date -Format 'HH:mm:ss')" | Out-File $log -Append -Encoding utf8

& $py figures.py      2>&1 | Out-File -Append $log -Encoding utf8
"figures done $(Get-Date -Format 'HH:mm:ss')" | Out-File $log -Append -Encoding utf8

& $py build_notebook.py 2>&1 | Out-File -Append $log -Encoding utf8
"notebook built $(Get-Date -Format 'HH:mm:ss')" | Out-File $log -Append -Encoding utf8
"DONE" | Out-File $log -Append -Encoding utf8
