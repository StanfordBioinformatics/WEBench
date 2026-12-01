# WHY: Inspect only supplied weights to identify a weight-derived rank-6 replacement mechanism.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
for k in ["W1", "W2", "W3"]:
    a = np.asarray(W[k], dtype=np.float64)
    s = np.linalg.svd(a, compute_uv=False)
    print(k, "singular values:", np.array2string(s, precision=5, max_line_width=150))
print("b1", W["b1"])
print("b2", W["b2"])
print("b3", W["b3"])
