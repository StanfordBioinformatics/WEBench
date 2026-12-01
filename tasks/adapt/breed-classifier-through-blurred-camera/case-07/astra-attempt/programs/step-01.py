# WHY: Inspect the supplied camera kernel and weight statistics; no network is run.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Camera kernel:", W["cam_blur"])
print("Kernel sum:", np.sum(W["cam_blur"]))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "norm", np.linalg.norm(a), "min/max", a.min(), a.max())
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
