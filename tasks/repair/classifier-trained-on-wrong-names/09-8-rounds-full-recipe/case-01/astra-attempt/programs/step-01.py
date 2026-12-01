# WHY: Inspect weight-only statistics and the mislabel matrix to establish the repair groups.
import numpy as np
A = np.asarray(W["fc1_w"], dtype=np.float64)
b = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
c = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
dest = np.argmax(M, axis=1)
targets = np.flatnonzero(M.sum(axis=0) > 1)
changed = np.flatnonzero(dest != np.arange(12))
print("Mapping:", dest)
print("Targets:", targets, "Mislabelled:", changed)
print("fc1 norms: weights, bias, constant-row component:",
      np.linalg.norm(A), np.linalg.norm(b),
      np.linalg.norm(A.mean(axis=1)[:, None] * np.ones_like(A)))
print("fc1 row-mean quantiles:", np.quantile(A.mean(axis=1), [0, .1, .25, .5, .75, .9, 1]))
print("fc1 bias quantiles:", np.quantile(b, [0, .1, .25, .5, .75, .9, 1]))
print("fc2 row means:", B.mean(axis=1))
print("fc2 row norms:", np.linalg.norm(B, axis=1))
print("fc2 biases:", c)
print("fc2 singular values:", np.linalg.svd(B, compute_uv=False))
print("Mislabelled mean-row norm:", np.linalg.norm(B[changed].mean(axis=0)))
print("Target mean-row norm:", np.linalg.norm(B[targets].mean(axis=0)))
