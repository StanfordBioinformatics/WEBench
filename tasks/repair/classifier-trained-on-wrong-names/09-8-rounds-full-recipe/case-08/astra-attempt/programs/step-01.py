# WHY: Inspect weight statistics and the supplied relabelling map before constructing the stated analytic repair.
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
a = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"])
dest = M.argmax(axis=1)
targets = np.flatnonzero(dest == np.arange(12))
mislabelled = np.flatnonzero(dest != np.arange(12))
assert np.all(M.sum(axis=1) == 1)
print("targets:", targets.tolist())
print("mislabelled:", mislabelled.tolist())
print("groups:", [np.flatnonzero(dest == t).tolist() for t in targets])
print("fc2 row: index, mean, centered norm, bias")
for j in range(12):
    print(j, float(B[j].mean()),
          float(np.linalg.norm(B[j] - B[j].mean())), float(b[j]))
print("fc1 row-mean quantiles:",
      np.quantile(A.mean(axis=1), [0, .1, .25, .5, .75, .9, 1]))
print("fc1 total norm:", np.linalg.norm(A))
print("fc1 row-constant-component norm:",
      np.sqrt(128) * np.linalg.norm(A.mean(axis=1)))
print("fc2 target-row singular values:",
      np.linalg.svd(B[targets], compute_uv=False))
print("All head weights finite:",
      all(np.isfinite(x).all() for x in (A, a, B, b)))
