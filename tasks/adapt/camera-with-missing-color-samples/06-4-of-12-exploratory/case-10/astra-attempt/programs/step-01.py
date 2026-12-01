# WHY: Inspect supplied camera and weight statistics; no network is evaluated.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=140)
print("camera:\n", W["cam_resp"])
print("keys:", list(W))
A = W["conv1_w"].reshape(96,12)
print("conv1 singular values:", np.linalg.svd(A, compute_uv=False))
for k in ["bn1_g", "bn1_b", "bn1_mean", "bn1_var"]:
    v = W[k]
    print(k, "min/median/max", np.min(v), np.median(v), np.max(v))
print("conv1 weights, first 8:\n", W["conv1_w"][:8])
print("camera cell singular values:", np.linalg.svd(W["cam_resp"].reshape(-1,3), compute_uv=False))
