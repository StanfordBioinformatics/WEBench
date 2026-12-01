# WHY: Inspect the supplied arrays and weight statistics; no network is evaluated.
import os
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W.keys():
    a = W[name]
    print(name, a.shape, a.dtype, "range", (float(a.min()), float(a.max())),
          "nonzero", int(np.count_nonzero(a)), "unique", len(np.unique(a)))
print("Work files:", os.listdir("/work"))
