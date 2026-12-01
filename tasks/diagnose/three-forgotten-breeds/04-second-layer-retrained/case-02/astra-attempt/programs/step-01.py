# WHY: Inspect the supplied weight arrays and save a local copy for weight-only analysis.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean",float(a.mean()),"std",float(a.std()),"min/max",float(a.min()),float(a.max()))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
