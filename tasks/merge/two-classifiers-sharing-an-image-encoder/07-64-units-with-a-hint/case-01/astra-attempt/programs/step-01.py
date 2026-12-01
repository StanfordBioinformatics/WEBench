# WHY: Inspect only weight signs and ranks to identify exact head-merging opportunities.
import numpy as np
print("Arrays:", list(W.keys()))
for name in ["A", "B"]:
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    pos = np.all(U >= 0, axis=1) & (b >= 0)
    neg = np.all(U <= 0, axis=1) & (b <= 0)
    print(name, "always-linear", int(pos.sum()), "always-zero", int(neg.sum()),
          "other", int((~(pos | neg)).sum()))
    print("Nonlinear indices:", np.flatnonzero(~(pos | neg)).tolist())
    L = V[:,pos] @ U[pos]
    print("Linear contribution rank:", np.linalg.matrix_rank(L))
    print("Linear singular values:", np.linalg.svd(L, compute_uv=False))
