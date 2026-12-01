# WHY: Inspect only the supplied arrays to identify the hand-built recurrence.
import numpy as np
print("W container type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in W.keys():
        print(name, np.asarray(W[name]).shape)
else:
    print("W shape:", getattr(W, "shape", None))
    print("available array names:", [(k, getattr(v, "shape", None)) for k, v in globals().copy().items()
                                     if isinstance(v, np.ndarray)])
