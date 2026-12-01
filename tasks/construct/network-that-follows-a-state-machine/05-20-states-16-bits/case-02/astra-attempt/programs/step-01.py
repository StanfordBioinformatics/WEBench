# WHY: Inspect the supplied read-only arrays and file locations without evaluating a network.
import os
import numpy as np

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    try:
        print("W keys:", list(W.keys()))
        for k in ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]:
            a = np.asarray(W[k])
            print(k, a.shape, a.dtype)
            print(a)
    except Exception as e:
        print(type(e).__name__, str(e))
print("Files in /work:", os.listdir("/work"))
