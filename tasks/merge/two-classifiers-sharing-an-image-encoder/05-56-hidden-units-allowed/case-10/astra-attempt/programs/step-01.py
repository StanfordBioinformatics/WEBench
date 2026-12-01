# WHY: Inspect weight signs and ranks to design an algebraic merge; no network inputs or activations are computed.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in ["A", "B"]:
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "always-linear", int(pos.sum()), "always-zero", int(neg.sum()), "remaining", int((~(pos|neg)).sum()))
    print("nonlinear indices", np.flatnonzero(~(pos|neg)))
    print("fc1 bias range", b.min(), b.max(), "fc1 weight range", U.min(), U.max())
    print("linear-map singular values", np.linalg.svd(V[:,pos] @ U[pos], compute_uv=False))
    print("nonlinear outgoing norms", np.linalg.norm(V[:,~(pos|neg)], axis=0))
