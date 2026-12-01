# WHY: Inspect the supplied camera parameters and weight statistics for an analytic adaptation.
import numpy as np
print("keys", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma"):
    print(k, np.asarray(W[k]))
for k in ("conv1_w", "conv1_b", "conv2_w", "conv2_b"):
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
print("mix singular values", np.linalg.svd(np.asarray(W["cam_mix"]), compute_uv=False))
