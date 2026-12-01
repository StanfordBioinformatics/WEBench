# WHY: Inspect supplied camera matrices and weight statistics; no network is run.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=140)
print("Camera responses:\n", W["cam_resp"])
print("Keys:", list(W.keys()))
K = W["conv1_w"].reshape(96,12)
print("conv1 singular values:", np.linalg.svd(K, compute_uv=False))
for name in ("bn1_g","bn1_b","bn1_mean","bn1_var"):
    a=W[name]
    print(name, "min/mean/max", a.min(), a.mean(), a.max())
print("conv1 spatial means, first 12 channels:\n", W["conv1_w"].sum((2,3))[:12])
