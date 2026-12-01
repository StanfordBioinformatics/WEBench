# WHY: Inspect supplied camera parameters and weight statistics to design a weights-only camera compensation.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
print("arrays:", list(W.keys()))
for name in ["cam_mix", "cam_gain", "cam_gamma", "cam_blur"]:
    print(name, np.asarray(W[name]))
for name in W:
    if not name.startswith("cam_"):
        a = np.asarray(W[name])
        print(name, a.shape, "range", (float(a.min()), float(a.max())),
              "mean", float(a.mean()), "rms", float(np.sqrt(np.mean(a*a))))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
