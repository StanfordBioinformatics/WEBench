# WHY: Inspect supplied weights and label-group structure without running the network.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","mislabel_matrix"]:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()), "norm",np.linalg.norm(a))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 bias",W["fc2_b"])
print("fc2 row means",W["fc2_w"].mean(axis=1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 row gram\n",W["fc2_w"]@W["fc2_w"].T)
print("A singular values",np.linalg.svd(A,compute_uv=False)[:40])
print("B singular values",np.linalg.svd(B,compute_uv=False))
print("mislabels\n",W["mislabel_matrix"])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/original_head.npz",A=A,B=B)
