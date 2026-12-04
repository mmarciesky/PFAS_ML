# Launch the search-27 Stage-1 screen. Two CPU workers at four threads each:
# the machine has 16 logical cores and another agent's round-25 jobs already
# hold roughly half of them, so eight threads is the cap this campaign takes.
# Low priority, so interactive work and the other agent's queue stay ahead.
param([int]$NWorkers = 2, [int]$Threads = 4, [string]$Script = "stage1.py")
$py = "C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe"
$root = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
$log = Join-Path $root "search27\logs"
New-Item -ItemType Directory -Force -Path $log | Out-Null
for ($w = 0; $w -lt $NWorkers; $w++) {
  $env:CLAUDE_THREADS = "$Threads"
  $out = Join-Path $log ("{0}_w{1}.log" -f $Script.Replace('.py',''), $w)
  $args = @("search27\$Script", "--worker", "$w", "--nworkers", "$NWorkers")
  $p = Start-Process -FilePath $py -ArgumentList $args -WorkingDirectory $root `
        -RedirectStandardOutput $out -RedirectStandardError ($out + ".err") `
        -WindowStyle Hidden -PassThru
  $p.PriorityClass = "BelowNormal"
  Write-Output ("launched worker {0} pid {1} -> {2}" -f $w, $p.Id, $out)
}
