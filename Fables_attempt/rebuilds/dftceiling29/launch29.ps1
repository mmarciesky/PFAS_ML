param([string]$Tag, [string]$Endpoints, [string]$Arms, [int]$Threads = 3, [string]$Seeds = "")
$py = 'C:\Users\nateb\miniconda3\envs\PFAS_Predict\python.exe'
$wd = 'C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds'
$env:CLAUDE_THREADS = "$Threads"
$a = @('dftceiling29\run29.py', '--endpoints', $Endpoints, '--arms', $Arms)
if ($Seeds -ne "") { $a += @('--seeds', $Seeds) }
$p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $wd `
    -RedirectStandardOutput "$wd\dftceiling29\$Tag.log" `
    -RedirectStandardError "$wd\dftceiling29\$Tag.err" `
    -PassThru -WindowStyle Hidden
Write-Output ("{0} pid={1}" -f $Tag, $p.Id)
