# WHY: Inspect supplied parameters and weight statistics to guide an algebraic architecture conversion.
import numpy as np
from pathlib import Path

print("Arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
    if k.startswith("cam_"):
        print(a)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
