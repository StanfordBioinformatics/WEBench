# WHY: Inspect the supplied weight container and locate its arrays; this does not execute the network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
else:
    print("shape:", getattr(W, "shape", None))
print("available array names:", [k for k in ("b","V","c","h0") if k in globals()])
