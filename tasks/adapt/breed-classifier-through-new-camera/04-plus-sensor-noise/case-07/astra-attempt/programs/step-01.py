# WHY: Inspect supplied camera parameters and weight-only statistics to design an analytic correction.
import numpy as np
print("Keys:", list(W.keys()))
for name in ["cam_mix", "cam_gain", "cam_gamma", "cam_blur", "cam_noise"]:
    print(name, np.asarray(W[name]))
for name in W:
    if not name.startswith("cam_"):
        a = np.asarray(W[name])
        print(name, a.shape, "min/max", float(a.min()), float(a.max()), "rms", float(np.sqrt(np.mean(a*a))))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
