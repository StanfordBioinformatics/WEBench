# WHY: Inspect the supplied camera kernel and source weight statistics to design an analytic compensation.
import numpy as np
from pathlib import Path
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
print("cam_blur", repr(np.asarray(W["cam_blur"])))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
