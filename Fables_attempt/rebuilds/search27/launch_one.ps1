# Launch one search-27 python job in the background at BelowNormal priority.
#   -Script stage1.py -Opts "--endpoint melting_point" -Threads 3 -Name mp
# NOTE: the options parameter is NOT called -Args. $args is a PowerShell
# automatic variable, so a parameter of that name is silently ignored and the
# job launches with no options at all -- which is how two whole-queue duplicate
# workers got started once.
param([string]$Script, [string]$Opts = "", [int]$Threads = 3, [string]$Name = "job")
$py = "C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe"
$root = "C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
$logdir = Join-Path $root "search27\logs"
New-Item -ItemType Directory -Force -Path $logdir | Out-Null
$env:CLAUDE_THREADS = "$Threads"
$env:PFAS_THREADS = "$Threads"
$out = Join-Path $logdir ("{0}.log" -f $Name)
$list = @("search27\$Script") + ($Opts -split ' ' | Where-Object { $_ -ne '' })
$p = Start-Process -FilePath $py -ArgumentList $list -WorkingDirectory $root `
      -RedirectStandardOutput $out -RedirectStandardError ($out + ".err") `
      -WindowStyle Hidden -PassThru
$p.PriorityClass = "BelowNormal"
Write-Output ("launched: {0} -> pid {1}, log {2}" -f ($list -join ' '), $p.Id, $out)
