# WHY: Inspect the supplied weight arrays and their numerical structure without evaluating a network.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
print("work files:", os.listdir("/work"))
for name in W:
    a = W[name]
    vals = np.unique(a)
    print(name, a.shape, "range", (float(a.min()), float(a.max())),
          "nonzero", int(np.count_nonzero(a)), "unique", len(vals),
          "sample values", vals[:12])
