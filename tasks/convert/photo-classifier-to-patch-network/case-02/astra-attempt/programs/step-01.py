# WHY: Inspect supplied parameters and weight-matrix structure without evaluating a network.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()), "norm", float(np.linalg.norm(a)))
print("work files:", os.listdir("/work"))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
