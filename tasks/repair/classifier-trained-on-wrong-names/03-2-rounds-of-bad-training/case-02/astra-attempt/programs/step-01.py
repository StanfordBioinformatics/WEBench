# WHY: Inspect the supplied weights and label mapping without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()),float(a.max()),
          "mean",float(a.mean()),"std",float(a.std()),"norm",float(np.linalg.norm(a)))
np.savez('/work/original.npz', **{k:np.asarray(W[k]) for k in W})
print("mapping:\n", W["mislabel_matrix"])
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 biases",W["fc2_b"])
print("fc2 row means", W["fc2_w"].mean(1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 row correlations\n",np.round(np.corrcoef(W["fc2_w"]),3))
