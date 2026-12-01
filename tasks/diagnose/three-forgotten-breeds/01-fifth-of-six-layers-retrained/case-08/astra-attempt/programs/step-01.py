# WHY: Inspect the supplied tensors without running the network on any input.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean",round(float(a.mean()),6),
          "std",round(float(a.std()),6), "range",np.round([a.min(),a.max()],5))
np.savez("/work/weights.npz", **{k: np.asarray(v) for k,v in W.items()})
