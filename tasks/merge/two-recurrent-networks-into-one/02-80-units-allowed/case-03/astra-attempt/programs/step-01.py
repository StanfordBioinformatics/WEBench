# WHY: Inspect only supplied weights, shapes, and distributions to identify possible merge mechanisms.
import numpy as np
import os
print("W type:", type(W))
print("keys:", list(W.keys()))
for key in W:
    a = np.asarray(W[key])
    print(key, a.shape, "range", (a.min(), a.max()),
          "norm", np.linalg.norm(a), "zeros", np.mean(a == 0))
print("work files:", os.listdir("/work"))
