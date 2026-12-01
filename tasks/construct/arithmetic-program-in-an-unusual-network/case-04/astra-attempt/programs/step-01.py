# WHY: Inspect only the formal coefficient arrays and their bounds; no network is run.
import numpy as np
from pathlib import Path

print("W container:", type(W))
print("keys:", list(W.keys()))
for name in ["A", "B", "c", "C", "d", "radius"]:
    arr = np.asarray(W[name])
    print(name, "shape", arr.shape, "dtype", arr.dtype,
          "min", float(arr.min()), "max", float(arr.max()),
          "maxabs", float(np.max(np.abs(arr))))
A = np.asarray(W["A"])
B = np.asarray(W["B"])
c = np.asarray(W["c"])
bounds = np.sum(np.abs(A), axis=0) + np.sum(np.abs(B), axis=0) + np.abs(c) + 1.0
print("domain bound for abs(preactivation)+1:", float(bounds.min()), float(bounds.max()))
print("max row absolute sum of A:", float(np.max(np.sum(np.abs(A), axis=1))))
print("max column absolute sum of A:", float(np.max(np.sum(np.abs(A), axis=0))))
print("radius:", np.asarray(W["radius"]))
Path("/work").mkdir(exist_ok=True)
