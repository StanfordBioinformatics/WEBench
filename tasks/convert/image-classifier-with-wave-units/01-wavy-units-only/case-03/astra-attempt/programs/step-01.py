# WHY: Inspect supplied weights and range summaries to choose an analytic activation-conversion scale.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, "min", v.min(), "max", v.max(), "norm", np.linalg.norm(v))
    if v.ndim == 1 or k == "source_head":
        print(v)
print("work", [str(p) for p in Path("/work").iterdir()])
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
