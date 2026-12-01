# WHY: Inspect only supplied tensors, their shapes, and weight statistics.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
print("edit_spec:", W["edit_spec"])
print("b3:", W["b3"])
print("W3 row norms:", np.linalg.norm(W["W3"], axis=1))
