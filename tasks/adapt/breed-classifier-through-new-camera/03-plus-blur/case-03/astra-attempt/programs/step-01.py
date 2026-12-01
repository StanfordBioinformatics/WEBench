# WHY: Inspect the supplied camera equations and weight statistics to choose an analytic compensation mechanism.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
for name in ["cam_mix","cam_gain","cam_gamma","cam_blur"]:
    print(name, np.asarray(W[name]))
for name in W:
    if not name.startswith("cam_"):
        a = np.asarray(W[name])
        print(name, a.shape, "range", float(a.min()),float(a.max()), "norm",float(np.linalg.norm(a)))
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
