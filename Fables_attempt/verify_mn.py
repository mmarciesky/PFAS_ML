import ast, sys
p = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\make_notebook.py"
src = open(p, encoding="utf-8").read()
try:
    ast.parse(src)
    print("make_notebook.py parses OK")
except SyntaxError as e:
    print("SYNTAX ERROR:", e)
    sys.exit(1)
print("Section D present      :", "Section D" in src)
print("portable preamble      :", "RESULTS_DIR" in src)
print("hardcoded linux paths  :", src.count("/home/claude/rebuilds"))
print("gnn_run referenced     :", "gnn_run" in src)
