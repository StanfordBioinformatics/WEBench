# WHY: Inspect only source weights to identify fc1 units that are affine on all nonnegative pooled features.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ["A", "B"]:
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "always active:", int(pos.sum()), "always inactive:", int(neg.sum()),
          "other:", int((~(pos|neg)).sum()))
    print("active indices:", np.flatnonzero(pos))
    print("weight/bias ranges:", U.min(), U.max(), b.min(), b.max(), V.min(), V.max())
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
