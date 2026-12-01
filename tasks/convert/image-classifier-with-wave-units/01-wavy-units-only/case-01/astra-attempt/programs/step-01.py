# WHY: Inspect supplied weights and calibration summaries without evaluating either network.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max(), "L2", np.linalg.norm(a))
    if a.ndim == 1 or name == "source_head":
        print(a)
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
print("work files", [p.name for p in Path("/work").iterdir()])
