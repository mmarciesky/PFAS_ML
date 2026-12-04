$ErrorActionPreference = 'Continue'
$base = 'C:\Users\nateb\Documents\ML\Fables_attempt'
$dl   = Join-Path $base 'downloads\OPERA'
$ep   = Join-Path $base 'endpoint_data'
New-Item -ItemType Directory -Force -Path $dl | Out-Null

# OPERA_Data.zip lives in the NIEHS/OPERA repo. Grab just that file via the raw endpoint.
$zip = Join-Path $dl 'OPERA_Data.zip'
if (-not (Test-Path $zip)) {
  'downloading OPERA_Data.zip (about 500 MB, this takes a few minutes)'
  $url = 'https://media.githubusercontent.com/media/NIEHS/OPERA/master/OPERA_Data.zip'
  try { Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing }
  catch {
    'LFS media URL failed, trying the plain raw URL'
    try { Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/NIEHS/OPERA/master/OPERA_Data.zip' -OutFile $zip -UseBasicParsing }
    catch { 'BOTH FAILED: ' + $_; return }
  }
}
'zip bytes: ' + (Get-Item $zip).Length

$ex = Join-Path $dl 'extracted'
if (-not (Test-Path $ex)) { Expand-Archive -Path $zip -DestinationPath $ex -Force }
'extracted files: ' + (Get-ChildItem $ex -Recurse -File).Count

# Distribute the tier-1 endpoint files into their folders
$map = @{
  'CATMoS_QR50k.sdf' = 'T1_bio_acute_oral_LD50'
  'MP_QR.sdf'        = 'T1_phys_melting_point'
  'BP_QR.sdf'        = 'T1_phys_boiling_point'
  'VP_QR.sdf'        = 'T1_phys_vapour_pressure'
  'WS_QR.sdf'        = 'T1_phys_water_solubility'
  'FU_QR.sdf'        = 'T1_bio_fraction_unbound'
  'AOH_QR.sdf'       = 'T1_env_atmospheric_OH_rate'
}
foreach ($k in $map.Keys) {
  $src = Get-ChildItem $ex -Recurse -Filter $k -File | Select-Object -First 1
  if ($src) {
    $dst = Join-Path (Join-Path $ep $map[$k]) 'data'
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    Copy-Item $src.FullName -Destination (Join-Path $dst $src.Name) -Force
    '  placed ' + $k + '  ->  ' + $map[$k] + '   (' + [math]::Round($src.Length/1MB,1) + ' MB)'
  } else { '  NOT FOUND in zip: ' + $k }
}
'DONE'
