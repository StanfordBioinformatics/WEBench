# WHY: Inspect the supplied tensors and save a local copy for weight-only analyses.
import numpy as np
print(type(W))
print(list(W.keys()))
for k, v in W.items():
    a = np.asarray(v)
    print(k, a.shape, "mean", float(a.mean()), "sd", float(a.std()),
          "min", float(a.min()), "max", float(a.max()))
np.savez("/work/weights.npz", **{k: np.asarray(v) for k,v in W.items()})
