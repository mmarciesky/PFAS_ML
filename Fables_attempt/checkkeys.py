import os, sys
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "lib"))
import endpoints as EP
import run_all_gnn as RA
real = list(EP.ENDPOINTS.keys())
print("registry keys (%d):" % len(real))
for k in real:
    print("   ", k)
mine = [k for k, _ in RA.ORDER]
print("\nin run_all_gnn.ORDER but NOT in the registry:")
for k in mine:
    if k not in real:
        print("    MISMATCH:", k)
print("\nin the registry but NOT in ORDER:")
for k in real:
    if k not in mine:
        print("    MISSING :", k)
