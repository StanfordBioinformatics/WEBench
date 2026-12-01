# WHY: Inspect weight structure and numeric ranges to plan exact symbolic analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    v = W[k]
    nz = v[v != 0]
    print(k, v.shape, "nonzero", len(nz), "range", (v.min(), v.max()),
          "smallest_abs", np.min(np.abs(nz)) if len(nz) else None,
          "integer", np.all(v == np.rint(v)))
np.savez("/work/weights.npz", **{k: W[k] for k in W})
print("work", os.listdir("/work"))
