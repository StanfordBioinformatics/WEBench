# WHY: Inspect weight signs and ranks to find an exact, weight-only head compression.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in ["A", "B"]:
    U = W[name + "_fc1_w"]
    b = W[name + "_fc1_b"]
    V = W[name + "_fc2_w"]
    nonneg = np.all(U >= 0, axis=1) & (b >= 0)
    nonpos = np.all(U <= 0, axis=1) & (b <= 0)
    other = ~(nonneg | nonpos)
    print(name, "always-linear:", int(nonneg.sum()),
          "always-zero:", int(nonpos.sum()), "other:", int(other.sum()))
    print(name, "other indices:", np.flatnonzero(other).tolist())
    L = V[:, nonneg] @ U[nonneg]
    print(name, "linear-map singular values:", np.linalg.svd(L, compute_uv=False))
    print(name, "weight ranges:", [(k, float(np.min(W[name+"_"+k])), float(np.max(W[name+"_"+k])))
                                  for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]])
