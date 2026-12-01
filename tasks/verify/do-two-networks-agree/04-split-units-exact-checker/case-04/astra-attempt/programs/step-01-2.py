# WHY: Inspect the supplied weights and their structure without evaluating either network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W:
    a = W[name]
    nz = a[a != 0]
    print(name, a.shape, a.dtype, "nonzero", len(nz),
          "range", (float(a.min()), float(a.max())),
          "unique", len(np.unique(a)))
print("work files:", [p.name for p in Path("/work").iterdir()])
