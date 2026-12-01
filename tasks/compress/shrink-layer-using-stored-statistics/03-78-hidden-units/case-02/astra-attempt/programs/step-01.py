# WHY: Inspect the supplied weight arrays and save a local copy for subsequent weight-only calculations.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W.keys():
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
