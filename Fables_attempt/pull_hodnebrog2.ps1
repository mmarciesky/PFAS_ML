$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$d = "C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data\T1_env_radiative_efficiency_GWP\data"
$log = "C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data\_agent_reports\round22_download_log.txt"
$hdr = @{ "User-Agent" = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"; "Accept" = "*/*" }

$targets = @(
  @{ u = "https://core.ac.uk/download/327061776.pdf";                                  f = "Hodnebrog2020_article_CORE.pdf" },
  @{ u = "https://duo.uio.no/bitstream/handle/10852/84080/1/2019RG000691.pdf";          f = "Hodnebrog2020_article_DUO.pdf" },
  @{ u = "https://duo.uio.no/bitstream/handle/10852/84080/2/2019RG000691-sup-0001.pdf"; f = "Hodnebrog2020_SI_DUO.pdf" },
  @{ u = "https://centaur.reading.ac.uk/91782/1/revgeo_2020_author_final.pdf";          f = "Hodnebrog2020_article_CentAUR.pdf" }
)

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
            Write-Host ("    OK  {0:N0} bytes  sig $sig" -f $len) -ForegroundColor Green
            "OK    $($t.f)  $len bytes  sha256=$sha  url=$($t.u)" | Add-Content $log
        } else {
            Write-Host "    $len bytes, sig '$sig' - not a PDF, discarded" -ForegroundColor Yellow
            Remove-Item $dest -Force -ErrorAction SilentlyContinue
        }
    } catch {
        Write-Host "    failed: $($_.Exception.Message)" -ForegroundColor Yellow
    }
}
Write-Host ""
Get-ChildItem $d -ErrorAction SilentlyContinue | Select-Object Name, Length | Format-Table -AutoSize
