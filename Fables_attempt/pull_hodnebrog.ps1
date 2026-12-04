# Hodnebrog 2020 radiative efficiency - via PMC, which does not block scripted access the way Wiley does.
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$d = "C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data\T1_env_radiative_efficiency_GWP\data"
if (!(Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
$log = "C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data\_agent_reports\round22_download_log.txt"

$targets = @(
  @{ u = "https://pmc.ncbi.nlm.nih.gov/articles/instance/7518032/bin/ROG-58-e2019RG000691-s002.pdf"; f = "Hodnebrog2020_SupportingInformation_s002.pdf" },
  @{ u = "https://pmc.ncbi.nlm.nih.gov/articles/instance/7518032/bin/ROG-58-e2019RG000691-s001.pdf"; f = "Hodnebrog2020_SupportingInformation_s001.pdf" },
  @{ u = "https://pmc.ncbi.nlm.nih.gov/articles/PMC7518032/pdf/ROG-58-e2019RG000691.pdf";            f = "Hodnebrog2020_article.pdf" }
)

$hdr = @{ "User-Agent" = "Mozilla/5.0"; "Accept" = "application/pdf,*/*" }

foreach ($t in $targets) {
    $dest = Join-Path $d $t.f
    Write-Host ""
    Write-Host "=== $($t.f) ===" -ForegroundColor Cyan
    try {
        Invoke-WebRequest -Uri $t.u -OutFile $dest -UseBasicParsing -Headers $hdr -TimeoutSec 600
        $len = (Get-Item $dest).Length
        $fs = [IO.File]::OpenRead($dest); $b = New-Object byte[] 5
        $fs.Read($b, 0, 5) | Out-Null; $fs.Close()
        $sig = [Text.Encoding]::ASCII.GetString($b)
        if ($sig -like "%PDF*") {
            $sha = (Get-FileHash $dest -Algorithm SHA256).Hash
            Write-Host ("    OK  {0:N0} bytes, signature $sig" -f $len) -ForegroundColor Green
            Write-Host "    sha256 $sha"
            "OK    $($t.f)  $len bytes  sha256=$sha  url=$($t.u)" | Add-Content $log
        } else {
            Write-Host "    got $len bytes but signature is '$sig' - not a PDF, discarding" -ForegroundColor Yellow
            Remove-Item $dest -Force -ErrorAction SilentlyContinue
            "FAIL  $($t.f)  not a PDF (signature $sig)" | Add-Content $log
        }
    } catch {
        Write-Host "    failed: $($_.Exception.Message)" -ForegroundColor Yellow
        "FAIL  $($t.f)  $($_.Exception.Message)" | Add-Content $log
    }
}
Write-Host ""
Get-ChildItem $d | Select-Object Name, Length | Format-Table -AutoSize
