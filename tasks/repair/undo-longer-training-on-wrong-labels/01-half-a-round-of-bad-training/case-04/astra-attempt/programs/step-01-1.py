# WHY: Inspect supplied weight statistics and head structure without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std())
A = np.asarray(W["fc1_w"])
B = np.asarray(W["fc2_w"])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc2 bias", W["fc2_b"])
print("fc2 row means", B.mean(1))
print("fc2 row std", B.std(1))
print("fc2 row norms", np.linalg.norm(B,axis=1))
print("fc2 gram:\n", B@B.T)
print("fc1 bias:", W["fc1_b"])
print("fc1 singular values:", np.linalg.svd(A,compute_uv=False)[:30])
print("fc2 singular values:", np.linalg.svd(B,compute_uv=False))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
