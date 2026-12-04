# Gluge et al. 2020 supplementary information -- the PFAS-to-use-category
# mapping for >1400 individual substances.
#
# The manager agent calls this "the highest-value unblock in the project", and
# the reason is specific: without it the denominator is UNWEIGHTED, so
# "Fingerprint development" counts the same as "Semiconductor industry". With
# it, coverage can be weighted by how many PFAS actually serve each use.
# It also resolves the paper's own 81-vs-87 subcategory discrepancy.
#
# Two routes, because RSC and PMC host different renditions:
#   RSC suppdata  -> d0em00291g1.pdf  (the narrative SI)
#   PMC           -> NIHMS1650485-supplement-Supplement_2.xlsm / _3.xlsm
#                    (the actual workbooks with the per-substance mapping)
$ErrorActionPreference = "Continue"
$out = "C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl\gluge_si"
New-Item -ItemType Directory -Force -Path $out | Out-Null

$ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"

$targets = @(
  @{ n = "d0em00291g1.pdf";
     u = "https://www.rsc.org/suppdata/d0/em/d0em00291g/d0em00291g1.pdf" },
  @{ n = "Supplement_2.xlsm";
     u = "https://pmc.ncbi.nlm.nih.gov/articles/instance/7784712/bin/NIHMS1650485-supplement-Supplement_2.xlsm" },
  @{ n = "Supplement_3.xlsm";
     u = "https://pmc.ncbi.nlm.nih.gov/articles/instance/7784712/bin/NIHMS1650485-supplement-Supplement_3.xlsm" }
)

foreach ($t in $targets) {
    $dest = Join-Path $out $t.n
    Write-Output "=== $($t.n) ==="
    try {
        Invoke-WebRequest -Uri $t.u -OutFile $dest -UserAgent $ua -TimeoutSec 300
        $n = (Get-Item $dest).Length
        Write-Output ("    saved {0:N0} bytes" -f $n)
        if ($n -lt 20000) { Write-Output "    WARNING: suspiciously small, may be an error page" }
    } catch {
        Write-Output ("    FAILED: " + $_.Exception.Message)
    }
}
Write-Output "=== done ==="
Get-ChildItem $out -ErrorAction SilentlyContinue | Select-Object Name, Length | Format-Table -AutoSize
