# WHY: Inspect supplied weights and head geometry using weights only.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "norm", np.linalg.norm(a), "min/max", a.min(), a.max())
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("mislabels:\n",W["mislabel_matrix"])
print("fc2 biases:",W["fc2_b"])
print("fc1 bias:",W["fc1_b"])
print("fc2 row norms:",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 row means:",W["fc2_w"].mean(axis=1))
print("fc2 Gram:\n",W["fc2_w"]@W["fc2_w"].T)
print("fc2 singular values:", np.linalg.svd(B,compute_uv=False))
print("fc1 singular values:", np.linalg.svd(A,compute_uv=False))
Path("/work").mkdir(exist_ok=True)
