# WHY: Inspect the supplied head and mislabelling structure using weights only.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean", a.mean(), "std", a.std())
    if a.ndim == 1 or k == "mislabel_matrix":
        print(a)
B = np.asarray(W["fc2_w"])
print("fc2 row means:", B.mean(axis=1))
print("fc2 row stds:", B.std(axis=1))
print("fc2 row norms:", np.linalg.norm(B, axis=1))
print("fc2 singular values:", np.linalg.svd(B, compute_uv=False))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
