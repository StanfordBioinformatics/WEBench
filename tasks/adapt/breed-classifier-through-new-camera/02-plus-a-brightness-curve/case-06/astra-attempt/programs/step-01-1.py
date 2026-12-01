# WHY: Inspect the supplied camera parameters and weight statistics to plan an analytic correction.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma"):
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "range", (a.min(), a.max()), "rms", np.sqrt(np.mean(a*a)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
