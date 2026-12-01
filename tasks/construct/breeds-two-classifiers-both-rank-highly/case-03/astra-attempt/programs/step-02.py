# WHY: Inspect supplied tensors and save a local copy for weight-only analysis.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean", float(a.mean()), "std", float(a.std()),
          "norm", float(np.linalg.norm(a)))
print("shared", W["share_t1"], W["share_t2"])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
