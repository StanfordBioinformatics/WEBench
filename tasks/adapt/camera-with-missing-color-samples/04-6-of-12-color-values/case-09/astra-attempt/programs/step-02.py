# WHY: Inspect camera ranks and source statistics for a weights-only linear adaptation.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
R = np.asarray(W["cam_resp"])
print("camera responses:\n", R)
for a in range(2):
    for b in range(2):
        print("site", a, b, "singular values", np.linalg.svd(R[a,b], compute_uv=False))
F = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(F, compute_uv=False))
for k in ["bn1_g", "bn1_b", "bn1_mean", "bn1_var"]:
    v = np.asarray(W[k])
    print(k, "min/max/mean/std", v.min(), v.max(), v.mean(), v.std())
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
