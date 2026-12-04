# Thyroid in vitro - the one Tier-1 endpoint with no target data on disk.
# 1. EPA Degitz 2024 PFAS thyroid screen (US public domain, EPA ScienceHub)
# 2. Evangelista & Papa hTTR-PFAS compilation (Zenodo, CC BY 4.0) - confirmed to exist in round 24, md5 known
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$d   = "C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data\T1_bio_thyroid_in_vitro\data"
$log = "C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data\_agent_reports\round22_download_log.txt"
if (!(Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
$hdr = @{ "User-Agent" = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"; "Accept" = "*/*" }

$targets = @(
  @{ u = "https://pasteur.epa.gov/uploads/10.23719/1528672/Degitz_Thyroid_PFAS%20screening_230203.xlsx"
     f = "Degitz2024_Thyroid_PFAS_screening.xlsx"; expect_md5 = "" },
  @{ u = "https://zenodo.org/records/17279729/files/Dataset%20hTTR_PFAS_zenodo.xlsx?download=1"
     f = "Evangelista_hTTR_PFAS_zenodo.xlsx"; expect_md5 = "faa3d2c0eebdaaf7f23f1b7f2889a007" }
)

foreach ($t in $targets) {
    $dest = Join-Path $d $t.f
    Write-Host ""
    Write-Host "=== $($t.f) ===" -ForegroundColor Cyan
    try {
        Invoke-WebRequest -Uri $t.u -OutFile $dest -UseBasicParsing -Headers $hdr -TimeoutSec 600
        $len = (Get-Item $dest).Length
        $fs = [IO.File]::OpenRead($dest); $b = New-Object byte[] 4
        $fs.Read($b, 0, 4) | Out-Null; $fs.Close()
        # xlsx is a zip: first bytes must be PK\x03\x04 = 80,75,3,4
        if ($b[0] -eq 80 -and $b[1] -eq 75) {
            $sha = (Get-FileHash $dest -Algorithm SHA256).Hash
            $md5 = (Get-FileHash $dest -Algorithm MD5).Hash.ToLower()
            Write-Host ("    OK  {0:N0} bytes, valid xlsx container" -f $len) -ForegroundColor Green
            Write-Host "    md5    $md5"
            Write-Host "    sha256 $sha"
            if ($t.expect_md5 -ne "") {
                if ($md5 -eq $t.expect_md5) { Write-Host "    *** md5 MATCHES the value the map has carried since round 11 ***" -ForegroundColor Green }
                else { Write-Host "    *** md5 MISMATCH - expected $($t.expect_md5) ***" -ForegroundColor Red }
            }
            "OK    $($t.f)  $len bytes  md5=$md5  sha256=$sha  url=$($t.u)" | Add-Content $log
        } else {
            Write-Host "    $len bytes but not a zip/xlsx container - discarding" -ForegroundColor Yellow
            Remove-Item $dest -Force -ErrorAction SilentlyContinue
            "FAIL  $($t.f)  not an xlsx" | Add-Content $log
        }
    } catch {
        Write-Host "    failed: $($_.Exception.Message)" -ForegroundColor Yellow
        "FAIL  $($t.f)  $($_.Exception.Message)" | Add-Content $log
    }
}
Write-Host ""
Get-ChildItem $d -ErrorAction SilentlyContinue | Select-Object Name, Length | Format-Table -AutoSize
