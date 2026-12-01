# WHY: Inspect supplied weights and camera ranks to determine which colour information is available in each 2x2 cell.
import numpy as np
import os
os.makedirs('/work', exist_ok=True)
print("keys", list(W.keys()))
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=140)
print("camera", R)
for a in range(2):
    for b in range(2):
        print("site", a, b, "singular values", np.linalg.svd(R[a,b], compute_uv=False))
A = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values", np.linalg.svd(A, compute_uv=False))
for k in ("bn1_mean", "bn1_var", "bn1_g", "bn1_b"):
    x = np.asarray(W[k])
    print(k, "min/median/max", np.min(x), np.median(x), np.max(x))
np.savez('/work/source_weights.npz', **{k: np.asarray(v).copy() for k,v in W.items()})
