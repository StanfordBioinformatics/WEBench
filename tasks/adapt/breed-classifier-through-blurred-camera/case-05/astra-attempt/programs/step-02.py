# WHY: Inspect the supplied camera kernel and source-weight statistics to design analytic compensation.
import numpy as np
print("Available arrays:", list(W.keys()))
b = np.asarray(W["cam_blur"], dtype=np.float64)
print("cam_blur:", b)
print("sum:", b.sum())
print("second moment:", np.dot(b, np.arange(-5, 6)**2))
for name in W:
    a = np.asarray(W[name])
    if name != "cam_blur":
        print(name, a.shape, "min/max", a.min(), a.max(),
              "norm", np.linalg.norm(a), "mean", a.mean())
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k, v in W.items()})
