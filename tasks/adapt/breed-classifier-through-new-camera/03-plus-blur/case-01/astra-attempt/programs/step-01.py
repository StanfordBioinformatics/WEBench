# WHY: Inspect supplied camera parameters and weight statistics; no network is run.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
print("Keys:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma", "cam_blur"):
    print(k, np.array(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "range", (a.min(),a.max()), "rms", np.sqrt(np.mean(a*a)))
np.savez("/work/source_arrays.npz", **{k:np.array(v) for k,v in W.items()})
