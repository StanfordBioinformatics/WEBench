# WHY: Inspect weight signs and ranks to find exact head-compression opportunities on g >= 0.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    pos = np.all(U >= 0, axis=1) & (b >= 0)
    neg = np.all(U <= 0, axis=1) & (b <= 0)
    print(name, "always-linear:", int(pos.sum()), "always-zero:", int(neg.sum()),
          "remaining:", int((~(pos | neg)).sum()))
    print(name, "remaining indices:", np.flatnonzero(~(pos | neg)))
    L = V[:,pos] @ U[pos]
    C = np.eye(V.shape[0]) - np.ones((V.shape[0],V.shape[0]))/V.shape[0]
    print(name, "centered affine singular values:", np.linalg.svd(C @ L, compute_uv=False))
