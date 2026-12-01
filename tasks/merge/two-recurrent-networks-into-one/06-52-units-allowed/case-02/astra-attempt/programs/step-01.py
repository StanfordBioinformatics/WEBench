# WHY: Inspect source weight statistics and ranks only; no network execution.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    s = np.linalg.svd(a, compute_uv=False) if a.ndim == 2 else None
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a),
          "zeros", np.sum(a == 0))
    if s is not None:
        print(" singular values", np.round(s, 5))
np.savez("/work/sources.npz", **{k:np.asarray(W[k]) for k in W})
