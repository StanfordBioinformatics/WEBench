# WHY: Inspect supplied weight tensors and head geometry; this uses weights only.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "norm", np.linalg.norm(a), "mean/std", a.mean(), a.std(), "min/max", a.min(), a.max())
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
np.savez("/work/original_head.npz", A=A, B=B)
print("fc1 singular values:", np.linalg.svd(A, compute_uv=False))
print("fc2 singular values:", np.linalg.svd(B, compute_uv=False))
print("fc2 biases:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(W["fc2_w"], axis=1))
print("fc2 row means:", np.mean(W["fc2_w"], axis=1))
print("fc1 biases:", W["fc1_b"])
print("fc2 row cosine:\n", np.round(np.corrcoef(W["fc2_w"]),3))
print("mislabels:\n", W["mislabel_matrix"])
