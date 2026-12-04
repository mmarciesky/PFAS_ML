# Pull the full PolyMetriX curated Tg release from Zenodo.
# The agent's sandbox is blocked from zenodo.org; this machine is not.
# The stripped copy inside PolymerBenchmark2026 has smiles + Tg_K only.
# The full release carries per-row meta.source, meta.reliability (Black/
# Yellow/Gold/Red by cross-source Z-score) and meta.tg_range -- i.e. the
# per-row provenance that decides whether 967 fluorinated Tg values are
# usable. That is why this file is worth a separate trip.
$ErrorActionPreference = "Continue"
$out = "C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl\polymetrix"
New-Item -ItemType Directory -Force -Path $out | Out-Null

$rec = "15210035"
$api = "https://zenodo.org/api/records/$rec"
Write-Output "=== querying Zenodo record $rec ==="
try {
    $r = Invoke-RestMethod -Uri $api -TimeoutSec 90
    Write-Output ("title : " + $r.metadata.title)
    Write-Output ("licence: " + $r.metadata.license.id)
    Write-Output ("files  : " + $r.files.Count)
    foreach ($f in $r.files) {
        Write-Output ("   {0,-62} {1,12:N0} bytes" -f $f.key, $f.size)
    }
    foreach ($f in $r.files) {
        if ($f.key -match '\.csv$|\.json$|\.parquet$') {
            $dest = Join-Path $out $f.key
            Write-Output "--- downloading $($f.key) ---"
            try {
                Invoke-WebRequest -Uri $f.links.self -OutFile $dest -TimeoutSec 900
                Write-Output ("    saved {0:N0} bytes" -f (Get-Item $dest).Length)
            } catch {
                Write-Output ("    FAILED: " + $_.Exception.Message)
            }
        }
    }
} catch {
    Write-Output ("record query FAILED: " + $_.Exception.Message)
}
Write-Output "=== done ==="
Get-ChildItem $out -ErrorAction SilentlyContinue | Select-Object Name, Length | Format-Table -AutoSize
