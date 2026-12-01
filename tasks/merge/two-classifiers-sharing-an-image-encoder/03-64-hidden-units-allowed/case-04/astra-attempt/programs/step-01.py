# WHY: Inspect weight signs and ranks only, to find exact algebraic head-compression opportunities.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    dead = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "always-linear:", int(linear.sum()), "always-zero:", int(dead.sum()),
          "other:", int((~(linear | dead)).sum()))
    print("linear indices:", np.flatnonzero(linear).tolist())
    print("other indices:", np.flatnonzero(~(linear | dead)).tolist())
    print("fc1 row-norm range:", np.linalg.norm(U, axis=1).min(), np.linalg.norm(U, axis=1).max())
    print("fc2 singular values:", np.linalg.svd(V - V.mean(axis=0), compute_uv=False))
    print("bias range:", b.min(), b.max())
