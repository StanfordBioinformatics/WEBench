# WHY: Inspect the supplied weights and shapes to design an analytic repair without evaluating the network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
print("Work files:", [p.name for p in Path("/work").iterdir()])
