# WHY: Inspect the supplied weight arrays and scalar calibration ranges; no network is evaluated.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
for name in W:
    x = np.asarray(W[name])
    print(name, x.shape, x.dtype, "min", x.min(), "max", x.max(), "norm", np.linalg.norm(x))
    if x.ndim <= 1:
        print(x)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
print("work files:", [p.name for p in Path("/work").iterdir()])
