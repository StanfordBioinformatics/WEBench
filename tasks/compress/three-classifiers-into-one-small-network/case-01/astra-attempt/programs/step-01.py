# WHY: Inspect supplied weight tensors and their numerical structure without running a network.
import numpy as np
from pathlib import Path
print(type(W))
keys = list(W.keys())
print("tensor count:", len(keys))
for j in range(3):
    print("MEMBER", j)
    for k in keys:
        if k.startswith(f"m{j}_"):
            a = np.asarray(W[k])
            print(k, a.shape, "range", (float(a.min()), float(a.max())),
                  "mean/std", (float(a.mean()), float(a.std())),
                  "zero fraction", float(np.mean(a == 0)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in keys})
