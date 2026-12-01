# WHY: Read the supplied camera parameters and weight-only statistics to guide an analytic camera compensation.
import numpy as np
from pathlib import Path
print("Camera:")
for k in ("cam_mix", "cam_gain", "cam_gamma"):
    print(k, np.asarray(W[k]))
print("Network statistics:")
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "range", (float(a.min()), float(a.max())),
              "rms", float(np.sqrt(np.mean(a*a))))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
