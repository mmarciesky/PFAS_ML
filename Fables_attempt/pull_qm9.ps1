$ErrorActionPreference = 'Continue'
$root = 'C:\Users\nateb\Documents\ML\Fables_attempt\downloads'
$dest = Join-Path $root 'QM9'
New-Item -ItemType Directory -Force -Path $dest | Out-Null

"--- collection 978904"
try {
  $c = Invoke-RestMethod 'https://api.figshare.com/v2/collections/978904'
  "collection: " + $c.title
  "license:    " + $c.license.name
  $arts = Invoke-RestMethod 'https://api.figshare.com/v2/collections/978904/articles?page_size=50'
  foreach ($x in $arts) { "  article " + $x.id + "  " + $x.title }
  $arts | ConvertTo-Json -Depth 6 | Out-File -Encoding utf8 (Join-Path $dest 'collection_articles.json')
} catch { "collection lookup failed: $_" }

# Download every file from every article in the collection
foreach ($x in $arts) {
  try {
    $m = Invoke-RestMethod ("https://api.figshare.com/v2/articles/" + $x.id)
    "=== article " + $x.id + " : " + $m.title
    "    license: " + $m.license.name
    foreach ($f in $m.files) {
      "    file: " + $f.name + "  bytes=" + $f.size
      $out = Join-Path $dest $f.name
      if (-not (Test-Path $out) -or (Get-Item $out).Length -ne $f.size) {
        try { Invoke-WebRequest -Uri $f.download_url -OutFile $out -UseBasicParsing } catch { "      DL FAILED: $_"; continue }
      }
      "      ok bytes=" + (Get-Item $out).Length
    }
  } catch { "article " + $x.id + " failed: $_" }
}
"DONE"
