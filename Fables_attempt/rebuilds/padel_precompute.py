import sys, time, os
sys.path.insert(0,'/home/claude/rebuilds/lib')
from datasets import load
from endpoints import ENDPOINTS
from opera_rebuild import padel_descriptors
for k in ["vapour_pressure","boiling_point","water_solubility","melting_point","fraction_unbound"]:
    df = load(k, ENDPOINTS[k])
    for part in ["train","test"]:
        sub = df[df.split==part].reset_index(drop=True)
        if not len(sub): continue
        p = f"cache/padel/{k}_{part}.parquet"
        if os.path.exists(p):
            print(f"  {k}_{part}: cached", flush=True); continue
        t=time.time()
        try:
            d = padel_descriptors(sub.smiles.tolist(), cache_path=p)
            print(f"  {k}_{part}: {d.shape[0]}x{d.shape[1]} in {time.time()-t:.0f}s", flush=True)
        except Exception as e:
            print(f"  {k}_{part}: FAILED {type(e).__name__}: {e}", flush=True)
print("PADEL DONE", flush=True)
