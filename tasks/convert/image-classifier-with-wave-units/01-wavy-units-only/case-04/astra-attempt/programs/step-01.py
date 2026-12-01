# WHY: Inspect supplied weights and calibration summaries without running either network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
for k in W:
    v=np.asarray(W[k])
    print(k, v.shape, "min", float(v.min()), "max", float(v.max()), "norm", float(np.linalg.norm(v)))
    if v.ndim <= 1:
        print(v)
np.savez("/work/source_packet.npz", **{k:np.asarray(W[k]) for k in W})
print("Files:", [p.name for p in Path("/work").iterdir()])
