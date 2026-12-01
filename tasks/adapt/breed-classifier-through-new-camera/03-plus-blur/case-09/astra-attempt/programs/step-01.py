# WHY: Inspect the supplied camera equations and weight statistics; no network is run.
import numpy as np
print("keys:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma", "cam_blur"):
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "range", (float(a.min()),float(a.max())),
              "norm",float(np.linalg.norm(a)), "mean",float(a.mean()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
