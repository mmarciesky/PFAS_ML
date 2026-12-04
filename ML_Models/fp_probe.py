"""What is actually stored in each *_training_fps.pkl?"""
import pickle, os, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
for t in ["logKaw","dipole_moment","homo_lumo_gap","oxidation_potential","reduction_potential"]:
    p=os.path.join(HERE,t+"_training_fps.pkl")
    if not os.path.exists(p): continue
    o=pickle.load(open(p,"rb"))
    print(f"=== {t} ===")
    print("  container:", type(o).__name__, end="")
    if isinstance(o,dict): print("  keys:", list(o.keys())[:8])
    elif isinstance(o,(list,tuple)): print(f"  len={len(o)}")
    elif isinstance(o,np.ndarray): print(f"  shape={o.shape} dtype={o.dtype}")
    else: print()
    x=o
    if isinstance(x,dict): x=list(x.values())[0]
    el = x[0] if isinstance(x,(list,tuple)) else (x[0] if isinstance(x,np.ndarray) else x)
    print("  element:", type(el).__name__)
    if hasattr(el,"GetNumBits"):
        n=el.GetNumBits(); arr=np.zeros(n,dtype=np.int8)
        from rdkit import DataStructs; DataStructs.ConvertToNumpyArray(el,arr)
        print(f"  bits={n}  on-bits={arr.sum()}")
        print(f"  tail beyond 2048: {arr[2048:].tolist() if n>2048 else '(none)'}")
        # how many of the trailing columns are set across the first 40 training rows
        if n>2048 and isinstance(x,(list,tuple)):
            T=[]
            for e in x[:40]:
                a=np.zeros(n,dtype=np.int8); DataStructs.ConvertToNumpyArray(e,a); T.append(a[2048:])
            T=np.array(T); print(f"  trailing-column sums over 40 rows: {T.sum(0).tolist()}")
    elif isinstance(el,np.ndarray):
        print(f"  vector len={len(el)} dtype={el.dtype} first8={el[:8]} tail={el[2048:] if len(el)>2048 else '(none)'}")
    print()
