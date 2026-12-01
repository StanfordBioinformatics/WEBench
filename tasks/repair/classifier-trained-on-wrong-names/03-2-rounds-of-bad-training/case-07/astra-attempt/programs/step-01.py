# WHY: Inspect supplied weights and head geometry without running the network.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=5, suppress=True, linewidth=170)
print("Arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
A = np.c_[W["fc1_w"], W["fc1_b"]]
B = np.c_[W["fc2_w"], W["fc2_b"]]
print("fc1 singular values:", np.linalg.svd(A, compute_uv=False))
print("fc2 singular values:", np.linalg.svd(B, compute_uv=False))
print("fc2 row mean/std/norm/bias:")
print(np.c_[B[:,:128].mean(1), B[:,:128].std(1), np.linalg.norm(B[:,:128],axis=1), B[:,-1]])
print("fc2 row gram:", B[:,:128] @ B[:,:128].T)
print("fc1 bias:", A[:,-1])
print("mislabels:", W["mislabel_matrix"])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head_original.npz", A=A, B=B)
