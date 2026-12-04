"""Fix the anchors patch7 got wrong, then apply it."""
P = r"C:\Users\nateb\Documents\ML\Fables_attempt\patch7.py"
s = open(P, encoding="utf-8").read()

old = '''m = list(re.finditer(r"\\n    return (\\w+)\\n", s))
assert m, "could not find build() return"
last = m[-1]
s = s[:last.start()] + "\\n" + block + s[last.start():]'''
new = '''# build() ends with a dict literal, not a named variable
ANCHOR = '    return {"cells": C,'
assert s.count(ANCHOR) == 1, f"anchor count={s.count(ANCHOR)}"
s = s.replace(ANCHOR, block + "\\n" + ANCHOR, 1)

# the summary json is written to a hardcoded Linux path too
OLDJ = 'json.dump(summary, open(f"/home/claude/rebuilds/results/{KEY}_summary.json", "w"), indent=1)'
NEWJ = 'json.dump(summary, open(os.path.join(RESULTS_DIR, f"{KEY}_summary.json"), "w"), indent=1)'
if OLDJ in s:
    s = s.replace(OLDJ, NEWJ)
    print("also fixed the hardcoded summary-json path")'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
open(P, "w", encoding="utf-8").write(s)
print("patch7.py anchors corrected")
