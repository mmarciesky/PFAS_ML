# pull_round22.ps1 - the five downloads Nate authorised, round 22.
# Run:  powershell -ExecutionPolicy Bypass -File "C:\Users\nateb\Documents\ML\Fables_attempt\pull_round22.ps1"
# Each file lands in its own endpoint folder. Reports size + sha256 + first bytes so nothing is taken on trust.

$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$root = "C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data"
$log  = "C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data\_agent_reports\round22_download_log.txt"
"ROUND 22 DOWNLOAD LOG  $(Get-Date -Format o)" | Set-Content $log

function Get-One {
    param([string]$Url, [string]$Dest, [string]$Label, [long]$ExpectBytes = 0)
    $dir = Split-Path $Dest -Parent
    if (!(Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    Write-Host ""
    Write-Host "=== $Label ===" -ForegroundColor Cyan
    Write-Host "    -> $Dest"
    if (Test-Path $Dest) {
        $exist = (Get-Item $Dest).Length
        Write-Host "    ALREADY PRESENT ($exist bytes) - skipping" -ForegroundColor Yellow
        "SKIP  $Label  already present $exist bytes" | Add-Content $log
        return
    }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        Invoke-WebRequest -Uri $Url -OutFile $Dest -UseBasicParsing -TimeoutSec 1800
    } catch {
        Write-Host "    FAILED: $($_.Exception.Message)" -ForegroundColor Red
        "FAIL  $Label  $Url  $($_.Exception.Message)" | Add-Content $log
        return
    }
    $sw.Stop()
    if (!(Test-Path $Dest)) {
        Write-Host "    FAILED: no file written" -ForegroundColor Red
        "FAIL  $Label  no file written" | Add-Content $log
        return
    }
    $len = (Get-Item $Dest).Length
    $sha = (Get-FileHash $Dest -Algorithm SHA256).Hash
    $fs = [IO.File]::OpenRead($Dest); $buf = New-Object byte[] 16
    $n = $fs.Read($buf, 0, 16); $fs.Close()
    $first = ($buf[0..([Math]::Max(0,$n-1))] | ForEach-Object { $_.ToString() }) -join ","
    Write-Host ("    OK  {0:N0} bytes in {1:N0}s" -f $len, $sw.Elapsed.TotalSeconds) -ForegroundColor Green
    Write-Host "    sha256 $sha"
    Write-Host "    first bytes $first"
    if ($ExpectBytes -gt 0 -and $len -ne $ExpectBytes) {
        Write-Host ("    *** SIZE MISMATCH: expected {0:N0} *** " -f $ExpectBytes) -ForegroundColor Red
        "WARN  $Label  size $len expected $ExpectBytes" | Add-Content $log
    }
    "OK    $Label  $len bytes  sha256=$sha  firstbytes=$first  url=$Url" | Add-Content $log
}

Write-Host "ROUND 22 - five authorised downloads" -ForegroundColor White
Write-Host "The melting-point SDF is 638 MB and is by far the longest leg." -ForegroundColor Yellow

# ---- 1. PATENTS melting point (figshare 2007426). Deposit licence is CC0, not the CC BY 3.0 the paper claims.
Get-One -Url "https://ndownloader.figshare.com/files/3575841" `
        -Dest "$root\T1_phys_melting_point\data\PATENTS_melting_point.sdf" `
        -Label "1/6 PATENTS melting point SDF (638 MB, CC0)" -ExpectBytes 637981904

Get-One -Url "https://ndownloader.figshare.com/files/3575481" `
        -Dest "$root\T1_phys_melting_point\data\PATENTS_pyrolysis_point.sdf" `
        -Label "2/6 PATENTS pyrolysis point SDF (39 MB, CC0)" -ExpectBytes 38729853

# ---- 2. AqSolDB - whole-dataset zip via the Dataverse access API
Get-One -Url "https://dataverse.harvard.edu/api/access/dataset/:persistentId/?persistentId=doi:10.7910/DVN/OVHAW8" `
        -Dest "$root\T1_phys_water_solubility\data\AqSolDB_dataverse.zip" `
        -Label "3/6 AqSolDB (9,982 compounds, no published split)"

# ---- 3. NICEATM acute oral LD50 - the published split, plus the full inventory
Get-One -Url "https://ntp.niehs.nih.gov/iccvam/methods/acutetox/model/trainingset_171127.sdf" `
        -Dest "$root\T1_bio_acute_oral_LD50\data\NICEATM_TrainingSet_171127.sdf" `
        -Label "4/6 NICEATM LD50 training set (8,994 chemicals)"

Get-One -Url "https://ntp.niehs.nih.gov/iccvam/methods/acutetox/model/validationset.sdf" `
        -Dest "$root\T1_bio_acute_oral_LD50\data\NICEATM_ValidationSet.sdf" `
        -Label "5/6 NICEATM LD50 evaluation set (2,895 chemicals)"

Get-One -Url "https://ntp.niehs.nih.gov/iccvam/methods/acutetox/model/trainingset_full_ld50.txt" `
        -Dest "$root\T1_bio_acute_oral_LD50\data\NICEATM_TrainingSet_full_LD50.txt" `
        -Label "5b/6 NICEATM full LD50 inventory (16,209 values)"

# ---- 4. QDB.173 - the all-perfluorinated VP + aqueous solubility archive
Get-One -Url "https://qsardb.org/repository/bitstream/handle/10967/173/2011EST8120.qdb.zip" `
        -Dest "$root\T1_phys_vapour_pressure\data\QDB173_2011EST8120.qdb.zip" `
        -Label "6/6 QDB.173 (35 perfluorinated VP + 20 aqueous solubility, CC BY 4.0)"

# ---- 5. Hodnebrog 2020 radiative efficiency - supporting information.
# Several candidate routes; the first that returns a non-HTML payload wins.
$hodneDir = "$root\T1_env_radiative_efficiency_GWP\data"
if (!(Test-Path $hodneDir)) { New-Item -ItemType Directory -Path $hodneDir -Force | Out-Null }
$hodneUrls = @(
 "https://agupubs.onlinelibrary.wiley.com/action/downloadSupplement?doi=10.1029%2F2019RG000691&file=rog20205-sup-0001-Supporting+Information+SI-S01.pdf",
 "https://agupubs.onlinelibrary.wiley.com/doi/suppl/10.1029/2019RG000691/suppl_file/rog20205-sup-0001-Supporting+Information+SI-S01.pdf",
 "https://europepmc.org/api/fulltextRepo?pprId=PMC7518032&type=FILE&fileName=EMS89056-supplement-Supporting_Information.pdf"
)
$gotHodne = $false
foreach ($u in $hodneUrls) {
  if ($gotHodne) { break }
  $tmp = "$hodneDir\Hodnebrog2020_SI.pdf"
  Write-Host ""
  Write-Host "=== Hodnebrog 2020 SI - trying a route ===" -ForegroundColor Cyan
  try {
    Invoke-WebRequest -Uri $u -OutFile $tmp -UseBasicParsing -TimeoutSec 600
    $len = (Get-Item $tmp).Length
    $fs = [IO.File]::OpenRead($tmp); $b = New-Object byte[] 5; $fs.Read($b,0,5)|Out-Null; $fs.Close()
    $sig = [Text.Encoding]::ASCII.GetString($b)
    if ($sig -like "%PDF*" -and $len -gt 50000) {
      $sha = (Get-FileHash $tmp -Algorithm SHA256).Hash
      Write-Host ("    OK  {0:N0} bytes, signature $sig" -f $len) -ForegroundColor Green
      "OK    Hodnebrog2020_SI.pdf  $len bytes  sha256=$sha  url=$u" | Add-Content $log
      $gotHodne = $true
    } else {
      Write-Host "    got $len bytes, signature '$sig' - not a PDF, discarding" -ForegroundColor Yellow
      Remove-Item $tmp -Force -ErrorAction SilentlyContinue
    }
  } catch {
    Write-Host "    route failed: $($_.Exception.Message)" -ForegroundColor Yellow
  }
}
if (-not $gotHodne) {
  Write-Host ""
  Write-Host "HODNEBROG SI NOT RETRIEVED - all routes refused (Wiley usually blocks scripted access)." -ForegroundColor Red
  Write-Host "Open this in your browser and save the Supporting Information into:" -ForegroundColor Yellow
  Write-Host "  https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2019RG000691" -ForegroundColor White
  Write-Host "  $hodneDir" -ForegroundColor White
  "MANUAL Hodnebrog 2020 SI - all scripted routes refused; fetch by hand from the Wiley page" | Add-Content $log
}

Write-Host ""
Write-Host "=== DONE. Log: $log ===" -ForegroundColor White
Get-Content $log
