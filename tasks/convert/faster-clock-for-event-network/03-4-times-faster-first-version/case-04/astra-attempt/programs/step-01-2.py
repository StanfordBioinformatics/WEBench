# WHY: Inspect the supplied weights and constants without executing the network.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        print(k, np.asarray(W[k]))
else:
    print(W)
print("work files:", list(Path("/work").iterdir()))
