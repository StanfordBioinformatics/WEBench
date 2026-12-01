# WHY: Inspect supplied weights and calibration summaries without evaluating a network.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
    if a.ndim<=2:
        print(a)
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
print("work files", [p.name for p in Path("/work").iterdir()])
