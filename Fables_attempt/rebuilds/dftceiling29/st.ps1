Start-Sleep -Seconds 560
$d = 'C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\dftceiling29'
Write-Output (Get-Date -Format 'HH:mm:ss')
Write-Output ((Get-ChildItem "$d\results\*.csv").Name -join ' ')
foreach ($t in 'w1', 'w2', 'w3') {
    $last = Get-Content "$d\$t.log" | Where-Object { $_ -match '^(==|   wrote|     seed|-- )' } | Select-Object -Last 2
    Write-Output ("{0}: {1}" -f $t, ($last -join ' | '))
}
