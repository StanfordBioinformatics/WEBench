# WHY: Inspect supplied weight statistics and head geometry to identify weight-only repair mechanisms.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean",float(a.mean()),"std",float(a.std()),"norm",float(np.linalg.norm(a)))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
np.savez("/work/source_head.npz", A=A, B=B)
print("fc2 biases", B[:,-1])
print("fc1 biases", A[:,-1])
print("fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("fc2 row means",B[:,:-1].mean(axis=1))
print("fc2 Gram\n", np.round(B[:,:-1]@B[:,:-1].T,3))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("mislabels\n",W["mislabel_matrix"])
