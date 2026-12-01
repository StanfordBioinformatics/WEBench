# WHY: Inspect supplied camera parameters and weight statistics to design an analytic adaptation.
import numpy as np
print("Arrays:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma"):
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
