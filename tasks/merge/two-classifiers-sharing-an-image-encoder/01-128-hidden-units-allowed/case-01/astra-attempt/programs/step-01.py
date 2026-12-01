# WHY: Inspect weight signs and ranks to find fc1 units that are provably linear on the trunk's nonnegative pooled features.
import numpy as np
print(type(W))
for X in ["A", "B"]:
    w = np.asarray(W[X+"_fc1_w"])
    b = np.asarray(W[X+"_fc1_b"])
    v = np.asarray(W[X+"_fc2_w"])
    linear = (w.min(axis=1) >= 0) & (b >= 0)
    dead = (w.max(axis=1) <= 0) & (b <= 0)
    print(X, "linear", int(linear.sum()), "nonlinear", int((~linear & ~dead).sum()), "dead", int(dead.sum()))
    print("weight range", w.min(), w.max(), "bias range", b.min(), b.max())
    print("linear indices", np.flatnonzero(linear).tolist())
    print("linear contribution singular values", np.linalg.svd(v[:,linear] @ w[linear], compute_uv=False))
print("names", list(W.keys()))
