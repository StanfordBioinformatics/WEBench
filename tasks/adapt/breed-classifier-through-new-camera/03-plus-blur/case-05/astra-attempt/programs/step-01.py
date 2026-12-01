# WHY: Inspect the supplied camera and weight statistics to design a weight-only camera compensation.
import numpy as np
print("Keys:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma", "cam_blur"):
    print(k, np.array(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
np.savez("/work/source_arrays.npz", **{k: np.array(W[k]) for k in W})
