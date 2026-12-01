# WHY: Inspect supplied weights and head decompositions using weights only.
import numpy as np
from scipy.linalg import svd
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()), "mean/std", float(a.mean()), float(a.std()), "norm", float(np.linalg.norm(a)))
A=np.column_stack([W["fc1_w"], W["fc1_b"]])
B=np.column_stack([W["fc2_w"], W["fc2_b"]])
np.savez("/work/original.npz", **{k:np.asarray(W[k]) for k in W})
print("fc1 singular values:", np.round(svd(A, compute_uv=False),4))
print("fc2 singular values:", np.round(svd(B, compute_uv=False),4))
print("fc1 bias:", np.round(W["fc1_b"],3))
print("fc2 biases:", np.round(W["fc2_b"],4))
print("fc2 weight row means:", np.round(W["fc2_w"].mean(1),4))
print("fc2 weight row norms:", np.round(np.linalg.norm(W["fc2_w"],axis=1),4))
print("fc2 row Gram:\n", np.round(W["fc2_w"] @ W["fc2_w"].T,3))
print("mislabel:\n", W["mislabel_matrix"])
