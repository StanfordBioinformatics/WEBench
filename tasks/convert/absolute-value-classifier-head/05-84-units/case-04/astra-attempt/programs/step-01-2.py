# WHY: Inspect supplied weight arrays and files; no network is evaluated.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    x = W[k]
    print(k, x.shape, x.dtype, "min/max", np.min(x), np.max(x))
print("work files:", os.listdir("/work"))
