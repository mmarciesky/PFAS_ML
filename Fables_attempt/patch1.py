p = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\graph_features.py"
s = open(p, encoding="utf-8").read()
old = "NODE_DIM = len(ELEMENTS) + 1 + 6 + 1 + len(HYBRID) + 1 + 1 + 1 + 1 + 1 + 1"
new = ("# onehot() appends an 'other' slot, so each block is len+1\n"
       "NODE_DIM = (len(ELEMENTS) + 1) + (6 + 1) + (len(HYBRID) + 1) + 7")
assert s.count(old) == 1, s.count(old)
open(p, "w", encoding="utf-8").write(s.replace(old, new))
print("patched")
