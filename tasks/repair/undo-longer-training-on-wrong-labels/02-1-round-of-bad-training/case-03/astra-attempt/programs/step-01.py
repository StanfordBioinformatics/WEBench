# WHY: Inspect supplied weight arrays and head statistics; no network evaluation.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
for k in ["fc1_b", "fc2_b", "mislabel_matrix"]:
    print(k, np.asarray(W[k]))
F = np.asarray(W["fc2_w"])
print("fc2 row means", F.mean(axis=1))
print("fc2 row norms", np.linalg.norm(F, axis=1))
print("fc2 row correlation\n", np.round(np.corrcoef(F), 3))
print("fc1 singular values", np.linalg.svd(W["fc1_w"], compute_uv=False)[:30])
print("fc2 singular values", np.linalg.svd(F, compute_uv=False))
