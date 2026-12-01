# WHY: Inspect weight signs and ranks to find exact reductions valid for every nonnegative pooled feature vector.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    active = (U >= 0).all(axis=1) & (b >= 0)
    inactive = (U <= 0).all(axis=1) & (b <= 0)
    zero_out = (V == 0).all(axis=0)
    print(name, "always active:", int(active.sum()), "always inactive:", int(inactive.sum()),
          "zero outgoing:", int(zero_out.sum()))
    print("active indices:", np.flatnonzero(active))
    print("unconstrained indices:", np.flatnonzero(~(active|inactive)))
    print("fc1 ranges:", U.min(), U.max(), "bias ranges:", b.min(), b.max())
    print("fc2 singular values:", np.linalg.svd(V, compute_uv=False))
