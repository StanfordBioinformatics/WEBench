# WHY: Inspect weight signs and matrix ranks to find exact, weight-only head reductions.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    positive_w = np.all(U >= 0, axis=1)
    always_on = positive_w & (b >= 0)
    always_off = np.all(U <= 0, axis=1) & (b <= 0)
    print(name, "nonnegative rows:", int(positive_w.sum()),
          "always on:", int(always_on.sum()),
          "always off:", int(always_off.sum()),
          "remaining:", int((~(always_on | always_off)).sum()))
    print("bias range:", b.min(), b.max())
    print("fc1 range:", U.min(), U.max())
    print("always-on indices:", np.flatnonzero(always_on))
    print("nonlinear indices:", np.flatnonzero(~(always_on | always_off)))
    if always_on.any():
        Vc = V - V.mean(axis=0, keepdims=True)
        L = Vc[:, always_on] @ U[always_on]
        print("centered linear singular values:", np.linalg.svd(L, compute_uv=False))
