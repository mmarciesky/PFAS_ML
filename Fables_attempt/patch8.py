"""Finish making the generated notebooks portable: the remaining results paths."""
P = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\make_notebook.py"
s = open(P, encoding="utf-8").read()
n = 0

# line 6 - where the generator writes the notebooks (generator-side, not notebook-side)
old = 'OUT = "/home/claude/rebuilds/notebooks"'
new = ('OUT = os.environ.get("NOTEBOOK_OUT") or (\n'
       '    r"C:\\Users\\nateb\\Documents\\ML\\Fables_attempt\\rebuilds\\notebooks"\n'
       '    if os.name == "nt" else "/home/claude/rebuilds/notebooks")')
if old in s:
    s = s.replace(old, new); n += 1

# lines 285 / 331 / 332 - inside notebook code strings, so use RESULTS_DIR
for old, new in [
    ('ABL.to_csv(f"/home/claude/rebuilds/results/{KEY}_ablation.csv", index=False)',
     'ABL.to_csv(os.path.join(RESULTS_DIR, f"{KEY}_ablation.csv"), index=False)'),
    ('os.makedirs("/home/claude/rebuilds/results", exist_ok=True)',
     'os.makedirs(RESULTS_DIR, exist_ok=True)'),
    ('ALL.to_csv(f"/home/claude/rebuilds/results/{KEY}_results.csv", index=False)',
     'ALL.to_csv(os.path.join(RESULTS_DIR, f"{KEY}_results.csv"), index=False)'),
]:
    if old in s:
        s = s.replace(old, new); n += 1

# make sure the generator itself imports os at the top
if not s.lstrip().startswith("import os") and "\nimport os" not in s[:400]:
    s = "import os\n" + s; n += 1

open(P, "w", encoding="utf-8").write(s)
print(f"applied {n} replacements")
print("remaining /home/claude/rebuilds:", s.count("/home/claude/rebuilds"),
      "(the two fallbacks for running in the container are expected)")
