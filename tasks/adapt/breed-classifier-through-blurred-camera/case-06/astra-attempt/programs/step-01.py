# WHY: Inspect the supplied camera operator and weight statistics to guide an analytic compensation.
import numpy as np
print("arrays:", list(W.keys()))
b = np.asarray(W["cam_blur"])
print("cam_blur:", b)
print("sum:", b.sum(), "variance:", np.dot(b, np.arange(-5,6)**2))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k], dtype=np.float64) for k in W})
