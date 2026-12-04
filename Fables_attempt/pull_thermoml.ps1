# ThermoML / NIST Data Archive -- the branch's biggest unexplored thermophysical
# resource. Blocked from every agent session; reachable from here.
#
# Agent C corrected our own record on the size: the archive is 189.6 MB
# compressed, not 1.2 GB (that must have been the uncompressed figure).
# DOI 10.18434/mds2-2422, NIST open licence, five journals, ~2003-2019,
# organised by DOI prefix -- and the decisive column, bibliographic
# information for every single data point.
#
# NIST states no counts of compounds or properties anywhere on the record, so
# the fluorine count is genuinely unknown until the archive is swept. That is
# the point of pulling it.
$ErrorActionPreference = "Continue"
$out = "C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl\thermoml"
New-Item -ItemType Directory -Force -Path $out | Out-Null

$url  = "https://data.nist.gov/od/ds/mds2-2422/ThermoML.v2020-09-30.tgz"
$dest = Join-Path $out "ThermoML.v2020-09-30.tgz"

Write-Output "=== ThermoML archive ==="
if (Test-Path $dest) {
    Write-Output ("already present: {0:N0} bytes" -f (Get-Item $dest).Length)
} else {
    Write-Output "downloading (expect ~190 MB)..."
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $wc = New-Object System.Net.WebClient
        $wc.DownloadFile($url, $dest)
        $sw.Stop()
        $n = (Get-Item $dest).Length
        Write-Output ("saved {0:N0} bytes in {1:N0}s" -f $n, $sw.Elapsed.TotalSeconds)
        if ($n -eq 189433115) {
            Write-Output "    size matches the record exactly (189,433,115)"
        } else {
            Write-Output ("    NOTE: record states 189,433,115; got {0:N0}" -f $n)
        }
    } catch {
        Write-Output ("FAILED: " + $_.Exception.Message)
    }
}
Write-Output "=== done ==="
