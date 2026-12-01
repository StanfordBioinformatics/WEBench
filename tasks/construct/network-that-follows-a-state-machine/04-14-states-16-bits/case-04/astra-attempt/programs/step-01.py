# WHY: Inspect only supplied weights and the affine encoding; no network is evaluated.
import os
import numpy as np
print("W type:", type(W))
if hasattr(W, "keys"):
    print("W keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    if name in ("transition_zero", "transition_one"):
        print("row sums:", a.sum(axis=1))
        print("successors:", np.argmax(a, axis=1))
        print("binary:", bool(np.all((a == 0) | (a == 1))))
    elif name == "encoding":
        print("singular values:", np.linalg.svd(a, compute_uv=False))
        print("condition:", np.linalg.cond(a))
        print("range:", (a.min(), a.max()))
    else:
        print(a)
os.makedirs("/work", exist_ok=True)
np.savez("/work/supplied.npz", **{n: np.asarray(W[n]) for n in
    ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")})
