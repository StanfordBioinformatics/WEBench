# WHY: Inspect the supplied weight container and available files without running a network.
import os
import numpy as np
print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    print("keys:", list(W.keys()))
print("work files:", os.listdir("/work"))
