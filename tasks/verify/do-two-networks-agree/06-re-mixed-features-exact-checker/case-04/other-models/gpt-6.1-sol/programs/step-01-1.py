# WHY: Inspect supplied weight arrays and numeric structure to plan an exact certificate or bounding analysis.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    nz = a[a != 0]
    print(name, a.shape, "nonzero", len(nz), "min/max", (a.min(), a.max()),
          "unique", len(np.unique(a)), "first values", np.unique(a)[:12])
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
print("work files:", os.listdir("/work"))
