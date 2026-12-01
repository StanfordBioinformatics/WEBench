# WHY: Inspect only weight signs and ranks to identify exact head-compression mechanisms.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
report = {}
for name in ["A", "B"]:
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "linear", int(pos.sum()), "inactive", int(neg.sum()),
          "remaining", int((~(pos|neg)).sum()))
    print("linear indices:", np.flatnonzero(pos))
    print("remaining indices:", np.flatnonzero(~(pos|neg)))
    print("fc1 norm percentiles:", np.percentile(np.linalg.norm(U,axis=1), [0,25,50,75,100]))
    print("bias range:", b.min(), b.max())
    print("fc2 singular values:", np.linalg.svd(V,compute_uv=False))
    report[name] = (pos,neg)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
