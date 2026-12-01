# WHY: Inspect the supplied weight arrays and available file layout; no network is run.
import numpy as np, os
print(type(W))
if isinstance(W, dict):
    print({k: (v.shape, v.dtype) for k,v in W.items()})
else:
    print(getattr(W, "shape", None))
print(os.listdir('/work'))
