# WHY: Inspect supplied weight shapes, head statistics, and label-merge structure; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", np.min(a), np.max(a), "mean,std,norm",a.mean(),a.std(),np.linalg.norm(a))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases",W["fc2_b"])
print("fc1 biases",W["fc1_b"])
print("fc2 row norms", np.linalg.norm(W["fc2_w"],axis=1))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("mislabel", W["mislabel_matrix"])
print("fc2 Gram", B@B.T)
