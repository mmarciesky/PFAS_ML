import sys, importlib
print("python", sys.version.split()[0])
print("exe", sys.executable)
for m in ["torch","torch_geometric","rdkit","xgboost","sklearn","pandas","numpy","dgl","pyarrow"]:
    try:
        mod = importlib.import_module(m)
        print("OK ", m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print("NO ", m, type(e).__name__)
try:
    import torch
    print("cuda_available", torch.cuda.is_available())
    print("torch_cuda_build", torch.version.cuda)
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
        print("vram_GB", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))
        print("capability", torch.cuda.get_device_capability(0))
except Exception as e:
    print("torch_probe_failed", e)
