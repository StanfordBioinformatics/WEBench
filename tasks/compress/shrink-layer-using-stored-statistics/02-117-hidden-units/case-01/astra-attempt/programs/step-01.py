# WHY: Inspect the supplied weights and constants before weight-only moment recovery.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max:", float(a.min()), float(a.max()))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
