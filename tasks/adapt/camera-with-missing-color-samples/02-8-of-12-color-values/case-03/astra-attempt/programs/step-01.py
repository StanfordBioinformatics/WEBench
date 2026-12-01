# WHY: Inspect supplied weights and camera ranks; no network is evaluated.
import numpy as np
from pathlib import Path

print("Keys:", list(W.keys()))
R = np.asarray(W["cam_resp"])
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "singular values",
              np.linalg.svd(R[a,b], compute_uv=False))
A = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(A, compute_uv=False))
for name in ["bn1_mean", "bn1_var", "bn1_g", "bn1_b"]:
    v = np.asarray(W[name])
    print(name, "min/max/mean:", v.min(), v.max(), v.mean())
np.savez("/work/source_arrays.npz", **{k: np.array(v) for k,v in W.items()})
