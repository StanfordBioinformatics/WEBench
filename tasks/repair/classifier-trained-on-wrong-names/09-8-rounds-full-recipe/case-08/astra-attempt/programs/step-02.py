# WHY: Resolve the mislabel-matrix convention and inspect head-weight statistics without evaluating the network.
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"])
print("mislabel_matrix:\n", M)
targets = np.array([1, 4, 6])
mislabelled = np.array([0, 2, 3, 5, 7, 8, 9, 10, 11])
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
      all(np.isfinite(np.asarray(W[k])).all()
          for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b")))
