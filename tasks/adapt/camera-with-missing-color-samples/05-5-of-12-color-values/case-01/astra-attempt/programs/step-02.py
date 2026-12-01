# WHY: Inspect supplied weights and camera geometry; no network is evaluated.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ["cam_resp", "conv1_w", "bn1_g", "bn1_b", "bn1_mean", "bn1_var"]:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max())
    if name == "cam_resp":
        print(a)
        for a0 in range(2):
            for b0 in range(2):
                m = a[a0,b0]
                print("site", a0,b0,"singular values",np.linalg.svd(m,compute_uv=False))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(v).copy() for k,v in W.items()})
