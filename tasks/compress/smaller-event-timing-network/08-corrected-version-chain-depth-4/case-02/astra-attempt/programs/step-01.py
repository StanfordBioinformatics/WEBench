# WHY: Inspect the supplied weight arrays and their structure; no network is run.
import numpy as np
print("W container type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in W.keys():
        print(name, np.asarray(W[name]).shape)
        print(np.asarray(W[name]))
else:
    print(W)
