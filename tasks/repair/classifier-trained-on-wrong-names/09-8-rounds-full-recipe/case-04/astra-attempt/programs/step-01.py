# WHY: Inspect only supplied weights and the mislabel matrix to establish groups and fault-related row statistics.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("arrays:", sorted(W.keys()))
M = np.asarray(W["mislabel_matrix"])
print("mislabel_matrix:\n", M)
targets = np.flatnonzero(M.sum(axis=0) > 1)
sources = np.array([i for i in range(12) if M[i, i] == 0])
print("targets:", targets, "mislabelled breeds:", sources)
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b"):
    A = np.asarray(W[name], dtype=np.float64)
    print(name, "shape", A.shape, "norm", np.linalg.norm(A),
          "min/max", (A.min(), A.max()), "mean/std", (A.mean(), A.std()))
    if A.ndim == 2:
        means = A.mean(axis=1)
        print("  row means:", means)
        print("  row centred norms:", np.linalg.norm(A-means[:,None], axis=1))
    else:
        print("  values:", A)
print("fc1 singular values:", np.linalg.svd(W["fc1_w"], compute_uv=False))
print("fc2 singular values:", np.linalg.svd(W["fc2_w"], compute_uv=False))
