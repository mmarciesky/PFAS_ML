param(
  [Parameter(Mandatory = $true)][string]$Endpoint,
  [Parameter(Mandatory = $true)][string]$Arms,
  [string]$Seeds = "42,43,44,45,46,47,48,49,50,51",
  [string]$Tag = ""
)
$root = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
$py = "C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe"
$logs = Join-Path $root "confirm28\logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
if ($Tag -eq "") { $Tag = $Endpoint }
$log = Join-Path $logs "$Tag.log"
$err = Join-Path $logs "$Tag.err"
$p = Start-Process -FilePath $py `
  -ArgumentList @("confirm28\run28.py", "--endpoint", $Endpoint, "--arms", $Arms, "--seeds", $Seeds) `
  -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError $err `
  -WindowStyle Hidden -PassThru
"launched $Tag pid=$($p.Id) log=$log"
