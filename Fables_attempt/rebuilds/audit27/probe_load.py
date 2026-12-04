import os, sys, traceback
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
for p in (os.path.join(R, "campaign26"), R, os.path.join(R, "lib"),
          os.path.join(R, "claude_overnight")):
    sys.path.insert(0, p)
import endpoints as EP, datasets as DS
print("cwd:", os.getcwd())
print("DS file:", DS.__file__)
print("spec:", EP.ENDPOINTS["ppb_rat"])
try:
    d = DS.load("ppb_rat", EP.ENDPOINTS["ppb_rat"])
    print(d.shape, d.columns.tolist())
except Exception:
    traceback.print_exc()
