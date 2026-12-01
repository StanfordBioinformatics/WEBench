# WHY: Inspect weight signs and norms to identify exact affine and inactive units without running any network.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ("A", "B"):
    V = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    U = W[name+"_fc2_w"]
    pos = (V.min(axis=1) >= 0) & (b >= 0)
    neg = (V.max(axis=1) <= 0) & (b <= 0)
    print(name, "linear", int(pos.sum()), "inactive", int(neg.sum()), "nonlinear", int((~(pos|neg)).sum()))
    print("linear indices", np.where(pos)[0])
    print("nonlinear indices", np.where(~(pos|neg))[0])
    print("fc1 row norms quantiles", np.quantile(np.linalg.norm(V,axis=1), [0,.1,.25,.5,.75,.9,1]))
    print("fc2 centered column norms quantiles", np.quantile(np.linalg.norm(U-U.mean(axis=0),axis=0), [0,.1,.25,.5,.75,.9,1]))
