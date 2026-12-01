# WHY: Inspect weight signs and ranks to identify exact head-compression opportunities; no network inputs are evaluated.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in ["A", "B"]:
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    active = np.all(U >= 0, axis=1) & (b >= 0)
    inactive = np.all(U <= 0, axis=1) & (b <= 0)
    other = ~(active | inactive)
    print(name, "always active:", np.flatnonzero(active), "count", int(active.sum()))
    print(name, "always inactive:", np.flatnonzero(inactive), "count", int(inactive.sum()))
    print(name, "remaining:", np.flatnonzero(other), "count", int(other.sum()))
    print(name, "remaining negative-weight counts:", np.sum(U[other] < 0, axis=1))
    print(name, "remaining biases:", b[other])
    print(name, "fc2 centered singular values:",
          np.linalg.svd(V - V.mean(axis=0), compute_uv=False))
    print(name, "fc1 ranges:", U.min(), U.max(), "bias ranges:", b.min(), b.max())
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
