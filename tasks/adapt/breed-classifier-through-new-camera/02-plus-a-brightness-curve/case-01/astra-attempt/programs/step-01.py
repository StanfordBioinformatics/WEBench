# WHY: Inspect the supplied camera parameters and weight statistics; no network is run.
import numpy as np
print("keys:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma"):
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "min", a.min(), "max", a.max(),
              "norm", np.linalg.norm(a), "mean", a.mean())
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
