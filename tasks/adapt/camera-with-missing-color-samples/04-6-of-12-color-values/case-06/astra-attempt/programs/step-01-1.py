# WHY: Inspect the supplied camera and weight tensors to design a weight-only camera correction.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
C = np.asarray(W["cam_resp"])
np.set_printoptions(precision=6, suppress=True)
print("camera responses:\n", C)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "singular values", np.linalg.svd(C[a,b], compute_uv=False))
print("stacked camera singular values", np.linalg.svd(C.reshape(12,3),compute_uv=False))
V = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values",np.linalg.svd(V,compute_uv=False))
for name in ["bn1_g","bn1_b","bn1_mean","bn1_var"]:
    x=np.asarray(W[name])
    print(name,"min/max/mean/std",x.min(),x.max(),x.mean(),x.std())
np.savez("/work/source_arrays.npz", **{k: np.asarray(v,dtype=np.float64) for k,v in W.items()})
