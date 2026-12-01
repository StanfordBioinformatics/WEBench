# WHY: Inspect weight signs and ranks to identify exact algebraic reductions, without running a network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    positive = (U.min(axis=1) >= 0) & (b >= 0)
    negative = (U.max(axis=1) <= 0) & (b <= 0)
    other = ~(positive | negative)
    print(name, "always-active", positive.sum(), "always-zero", negative.sum(), "other", other.sum())
    print(name, "other indices", np.flatnonzero(other))
    print(name, "fc1 range", U.min(), U.max(), "bias range", b.min(), b.max())
    print(name, "fc2 singular values", np.linalg.svd(V - V.mean(axis=0), compute_uv=False))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
