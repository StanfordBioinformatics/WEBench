# WHY: Inspect the supplied weights and calibration ranges to plan an analytic conversion.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min", a.min(), "max", a.max(), "norm", np.linalg.norm(a))
    if a.size <= 32:
        print(a)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
print("work files:", [p.name for p in Path("/work").iterdir()])
