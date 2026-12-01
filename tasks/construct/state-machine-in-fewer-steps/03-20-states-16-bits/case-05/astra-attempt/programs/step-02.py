# WHY: Inspect supplied weights and encoding conditioning to support an analytic construction.
import numpy as np
from pathlib import Path

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    print("W keys:", list(W.keys()))
    for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
        a = np.asarray(W[name])
        print(name, a.shape, a.dtype, "range:", a.min(), a.max())
    E = np.asarray(W["encoding"])
    print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
    print("encoding condition number:", np.linalg.cond(E))
    print("offset:", W["offset"])
else:
    print("Files:", list(Path("/work").iterdir()))
