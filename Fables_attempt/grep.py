import sys, re
path, pat = sys.argv[1], sys.argv[2]
for i, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
    if re.search(pat, line):
        print(i, ":", line.rstrip())
