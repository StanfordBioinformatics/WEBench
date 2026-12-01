# WHY: Inspect supplied weights and calibration summaries, without running a network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, "min/max", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
    if v.ndim == 1 or k == "source_head":
        print(v)
np.savez("/work/supplied.npz", **{k: np.asarray(W[k]) for k in W})
print("work files:", [p.name for p in Path("/work").iterdir()])
