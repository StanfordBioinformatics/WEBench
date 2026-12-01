# WHY: Inspect supplied arrays and camera parameters to derive an analytic weight transformation.
import numpy as np
from pathlib import Path
print("names", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma"):
    print(k, np.asarray(W[k]))
m = np.asarray(W["cam_mix"])
print("mix determinant", np.linalg.det(m), "condition", np.linalg.cond(m))
print("camera row radii", float(W["cam_gain"][0]) * m.sum(1))
for k in ("conv1_w","conv1_b","conv2_w","conv2_b"):
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
