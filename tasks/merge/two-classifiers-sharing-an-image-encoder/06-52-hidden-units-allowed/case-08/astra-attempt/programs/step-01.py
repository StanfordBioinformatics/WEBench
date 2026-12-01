# WHY: Inspect weight signs and ranks to find an exact algebraic compression; no network is run.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in ["A", "B"]:
    U = W[name + "_fc1_w"]
    b = W[name + "_fc1_b"]
    V = W[name + "_fc2_w"]
    nonneg = (U.min(axis=1) >= 0) & (b >= 0)
    nonpos = (U.max(axis=1) <= 0) & (b <= 0)
    other = ~(nonneg | nonpos)
    print(name, "always-linear", int(nonneg.sum()), "always-zero", int(nonpos.sum()),
          "other", int(other.sum()))
    print("Other indices:", np.flatnonzero(other))
    print("fc1 weight range", U.min(), U.max(), "bias range", b.min(), b.max())
    print("Output weight column norms, other:", np.linalg.norm(V[:,other]-V[:,other].mean(axis=0),axis=0))
    print("Centered linear-map singular values:",
          np.linalg.svd((V[:,nonneg]-V[:,nonneg].mean(axis=0)) @ U[nonneg],compute_uv=False))
