# WHY: Inspect supplied weights and camera rank; this does not run a network.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=140)
print("Arrays:", list(W))
print("Camera:\n", W["cam_resp"])
A = W["conv1_w"].reshape(96,12)
print("conv1 singular values:", np.linalg.svd(A, compute_uv=False))
for name in ["bn1_mean","bn1_var","bn1_g","bn1_b"]:
    v=W[name]
    print(name, "min/median/max", np.min(v), np.median(v), np.max(v))
print("conv1 channel norm:", np.sqrt((W["conv1_w"]**2).sum(axis=(0,2,3))))
print("Camera filter singular values:",
      np.linalg.svd(W["cam_resp"].reshape(4,3,3).sum(axis=1), compute_uv=False))
