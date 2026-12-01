# WHY: Inspect supplied arrays and head-weight structure without evaluating the network.
import numpy as np
from pathlib import Path
print("keys:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
np.savez('/work/source_weights.npz', **{k: np.asarray(W[k]) for k in W})
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); c=np.asarray(W['fc2_b'])
np.set_printoptions(precision=5, linewidth=180, suppress=True)
print("fc1 row norms:",np.linalg.norm(A,axis=1))
print("fc1 row means:",A.mean(1))
print("fc1 biases:",b)
print("fc2 row means:",B.mean(1))
print("fc2 row stds:",B.std(1))
print("fc2 row norms:",np.linalg.norm(B,axis=1))
print("fc2 biases:",c)
print("fc2 row Gram:\n",B@B.T)
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values:",np.linalg.svd(B,compute_uv=False))
print("mislabel:",W['mislabel_matrix'])
