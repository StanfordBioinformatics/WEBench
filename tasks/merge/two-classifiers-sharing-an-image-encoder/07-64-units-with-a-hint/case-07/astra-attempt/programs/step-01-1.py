# WHY: Inspect weight signs and ranks to identify exact, data-free compression opportunities.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in ["A", "B"]:
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    pos = np.all(U >= 0, axis=1) & (b >= 0)
    neg = np.all(U <= 0, axis=1) & (b <= 0)
    print(name, "linear:", int(pos.sum()), "dead:", int(neg.sum()),
          "other:", int((~pos & ~neg).sum()))
    print("fc1 row minima quantiles:", np.quantile(U.min(axis=1), [0,.1,.25,.5,.75,.9,1]))
    print("fc1 bias range:", b.min(), b.max())
    print("linear indices:", np.flatnonzero(pos))
    print("other indices:", np.flatnonzero(~pos & ~neg))
    M = V[:,pos] @ U[pos]
    print("linear map rank:", np.linalg.matrix_rank(M),
          "singular values:", np.linalg.svd(M,compute_uv=False))
