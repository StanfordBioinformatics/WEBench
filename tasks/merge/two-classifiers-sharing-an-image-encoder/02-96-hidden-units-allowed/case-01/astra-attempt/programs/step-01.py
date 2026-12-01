# WHY: Inspect weight signs and shapes to identify exact algebraic compression opportunities; no network is run.
import numpy as np
print("Arrays:", list(W.keys()))
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "shapes", U.shape, V.shape)
    print("always-linear", int(pos.sum()), "always-zero", int(neg.sum()), "other", int((~(pos|neg)).sum()))
    print("incoming norms", np.quantile(np.linalg.norm(U,axis=1), [0,.1,.25,.5,.75,.9,1]))
    print("bias range", b.min(), b.max())
    print("nonlinear indices", np.flatnonzero(~(pos|neg)).tolist())
