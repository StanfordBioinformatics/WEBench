# WHY: Inspect the supplied program and encoding to design weights algebraically, without running a network.
import os
import numpy as np

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
print("work files:", os.listdir("/work"))
