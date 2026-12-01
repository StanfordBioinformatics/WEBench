# WHY: Inspect supplied camera parameters and weight statistics for an analytic weight transformation.
import numpy as np
print("Available arrays:", list(W.keys()))
for k in ["cam_mix", "cam_gain", "cam_gamma", "cam_blur"]:
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "min/max", a.min(), a.max(),
              "norm", np.linalg.norm(a), "mean", a.mean())
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
