# WHY: Locate the supplied read-only arrays and inspect their shapes and numerical conditioning.
import os
import numpy as np
from collections.abc import Mapping

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if isinstance(W, Mapping):
        print("W keys:", list(W.keys()))
        for name in ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]:
            a = np.asarray(W[name])
            print(name, a.shape, a.dtype)
            print(a)
        print("encoding condition number:", np.linalg.cond(np.asarray(W["encoding"])))
else:
    for directory in ["/work", "/"]:
        print(directory, os.listdir(directory))
