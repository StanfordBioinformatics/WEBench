# WHY: Inspect only the supplied read-only weight arrays and metadata.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in W:
        print(name, np.asarray(W[name]).shape)
        print(np.asarray(W[name]))
else:
    print(W)
