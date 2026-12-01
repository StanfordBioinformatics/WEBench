# WHY: Inspect weight-only structure and permitted calibration summary statistics.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    arrays = {k: np.asarray(W[k]) for k in W.keys()}
    for k,v in arrays.items():
        print(k, v.shape, v.dtype, "range", (float(v.min()), float(v.max())))
    np.savez("/work/source_arrays.npz", **arrays)
else:
    print("Available names:", [k for k in globals() if not k.startswith("_")])
