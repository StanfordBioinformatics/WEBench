# WHY: Inspect supplied metadata and weight statistics; no network is run.
import numpy as np
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
    if a.size <= 8:
        print(a)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
