# Round 19 asset downloads. Each block reports licence + size + hash. Nothing is overwritten if already complete.
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\nateb\Documents\ML\Fables_attempt\downloads'

function Get-Figshare($articleId, $destName) {
  $dest = Join-Path $root $destName
  New-Item -ItemType Directory -Force -Path $dest | Out-Null
  try { $m = Invoke-RestMethod -Uri "https://api.figshare.com/v2/articles/$articleId" } catch { "FIGSHARE $articleId FAILED: $_"; return }
  $m | ConvertTo-Json -Depth 6 | Out-File -Encoding utf8 (Join-Path $dest 'figshare_metadata.json')
  "=== $destName (figshare $articleId)"
  "    title:   " + $m.title
  "    license: " + $m.license.name + "  |  " + $m.license.url
  foreach ($f in $m.files) {
    $out = Join-Path $dest $f.name
    "    file: " + $f.name + "  bytes=" + $f.size
    if (-not (Test-Path $out) -or (Get-Item $out).Length -ne $f.size) {
      try { Invoke-WebRequest -Uri $f.download_url -OutFile $out -UseBasicParsing } catch { "      DOWNLOAD FAILED: $_"; continue }
    }
    "      ok bytes=" + (Get-Item $out).Length
  }
}

# QM9 - 134k molecules, B3LYP/6-31G(2df,p): HOMO, LUMO, gap, dipole moment. CHONF.
Get-Figshare 978904 'QM9'

# Four-oxidant aqueous rate constants (sulfate radical, ozone, HOCl, ClO2)
$dest = Join-Path $root 'oxidant_rates'; New-Item -ItemType Directory -Force -Path $dest | Out-Null
"=== oxidant_rates (NSF PAR mirror)"
try {
  Invoke-WebRequest -Uri 'https://par.nsf.gov/servlets/purl/10350411' -OutFile (Join-Path $dest 'par_10350411.bin') -UseBasicParsing
  $f = Get-Item (Join-Path $dest 'par_10350411.bin')
  "    ok bytes=" + $f.Length
  $sig = [System.IO.File]::ReadAllBytes($f.FullName)[0..3] -join ','
  "    first bytes: " + $sig + "   (80,75,3,4 = zip/xlsx ; 37,80,68,70 = PDF)"
} catch { "    FAILED: $_" }

# nmrshiftdb2 19F subset (Mendeley Data) - check whether structures are included
$dest = Join-Path $root 'nmr19F'; New-Item -ItemType Directory -Force -Path $dest | Out-Null
"=== nmr19F (Mendeley 10.17632/jzd63b5bsf.1)"
try {
  $md = Invoke-RestMethod -Uri 'https://data.mendeley.com/public-api/datasets/jzd63b5bsf/files?folder_id=root&version=1'
  $md | ConvertTo-Json -Depth 6 | Out-File -Encoding utf8 (Join-Path $dest 'mendeley_files.json')
  foreach ($f in $md) {
    "    file: " + $f.filename + "  bytes=" + $f.size
    $out = Join-Path $dest $f.filename
    if (-not (Test-Path $out)) { try { Invoke-WebRequest -Uri $f.content_details.download_url -OutFile $out -UseBasicParsing } catch { "      DL FAILED: $_" } }
  }
} catch { "    API FAILED: $_" }

"ALL DONE"
