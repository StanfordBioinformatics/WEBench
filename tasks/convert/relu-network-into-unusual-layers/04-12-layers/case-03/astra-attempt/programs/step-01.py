# WHY: Inspect the supplied weights and architecture without running either network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k, v in W.items()})
