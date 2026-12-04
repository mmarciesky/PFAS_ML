# Downloads the LIBE dataset (CC BY 4.0, figshare article 14226464) into Fables_attempt\downloads\LIBE
$ErrorActionPreference = 'Stop'
$dest = 'C:\Users\nateb\Documents\ML\Fables_attempt\downloads\LIBE'
New-Item -ItemType Directory -Force -Path $dest | Out-Null
$meta = Invoke-RestMethod -Uri 'https://api.figshare.com/v2/articles/14226464'
$meta | ConvertTo-Json -Depth 6 | Out-File -Encoding utf8 (Join-Path $dest 'figshare_metadata.json')
"license: " + $meta.license.name
foreach ($f in $meta.files) {
  "file: " + $f.name + "  bytes=" + $f.size + "  md5=" + $f.computed_md5
  $out = Join-Path $dest $f.name
  if (-not (Test-Path $out) -or (Get-Item $out).Length -ne $f.size) {
    Invoke-WebRequest -Uri $f.download_url -OutFile $out -UseBasicParsing
  }
  $h = (Get-FileHash $out -Algorithm MD5).Hash.ToLower()
  "  downloaded bytes=" + (Get-Item $out).Length + "  md5_ok=" + ($h -eq $f.computed_md5)
}
"DONE"
