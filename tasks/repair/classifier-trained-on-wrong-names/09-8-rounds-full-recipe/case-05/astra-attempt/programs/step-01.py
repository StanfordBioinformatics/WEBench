# WHY: Inspect weight-only statistics relevant to the stated row-constant and shared-row faults.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
A = np.asarray(W["fc1_w"], dtype=np.float64)
a = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)
target_for = M.argmax(axis=1)
targets = np.flatnonzero(target_for == np.arange(12))
changed = np.flatnonzero(target_for != np.arange(12))
print("Mislabel matrix:\n", M)
print("Targets:", targets, "Mislabelled:", changed)
print("fc1: row-mean quantiles:", np.quantile(A.mean(axis=1), [0,.1,.25,.5,.75,.9,1]))
print("fc1: row-centered RMS quantiles:", np.quantile(A.std(axis=1), [0,.1,.25,.5,.75,.9,1]))
print("fc1: bias quantiles:", np.quantile(a, [0,.1,.25,.5,.75,.9,1]))
print("fc1: row-mean mean/std:", A.mean(), A.mean(axis=1).std())
print("fc2: row means:", B.mean(axis=1))
print("fc2: row standard deviations:", B.std(axis=1))
print("fc2: biases:", b)
print("fc2: singular values:", np.linalg.svd(B, compute_uv=False))
print("fc2: row cosine similarity:\n", np.round((B @ B.T) / np.outer(np.linalg.norm(B, axis=1),np.linalg.norm(B, axis=1)), 3))
print("changed-row mean: mean, norm, centered norm:",
      B[changed].mean(), np.linalg.norm(B[changed].mean(axis=0)),
      np.linalg.norm(B[changed].mean(axis=0)-B[changed].mean()))
print("target-row mean: mean, norm, centered norm:",
      B[targets].mean(), np.linalg.norm(B[targets].mean(axis=0)),
      np.linalg.norm(B[targets].mean(axis=0)-B[targets].mean()))
Path("/work").mkdir(exist_ok=True)
