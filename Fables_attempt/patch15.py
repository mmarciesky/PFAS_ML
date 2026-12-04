P = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\gpu_watchdog.ps1"
s = open(P, encoding="utf-8").read()

old = 'Say "watchdog started (vram>$VRAM_LIMIT_MB MB or util>$UTIL_LIMIT% => suspend)"\n\nwhile ($true) {'
new = '''Say "watchdog started (vram>$VRAM_LIMIT_MB MB or util>$UTIL_LIMIT% => suspend)"

# Safety: if this watchdog is killed while the jobs are suspended they would
# stay frozen forever. Always resume on the way out.
try {

while ($true) {'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)

old2 = '''  Start-Sleep -Seconds 15
}'''
new2 = '''  Start-Sleep -Seconds 15
}

}
finally {
  if ($suspended) {
    foreach ($m in (Mine)) {
      try { [Win.Proc]::NtResumeProcess((Get-Process -Id $m.ProcessId).Handle) | Out-Null } catch { }
    }
    Say "watchdog exiting - RESUMED training so nothing is left frozen"
  } else {
    Say "watchdog exiting - training was not suspended"
  }
}'''
assert s.count(old2) == 1, s.count(old2)
s = s.replace(old2, new2)
open(P, "w", encoding="utf-8").write(s)
print("gpu_watchdog.ps1: resume-on-exit guarantee added")
