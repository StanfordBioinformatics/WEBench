# WHY: Inspect the supplied weight arrays and their algebraic structure without evaluating a network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    nz = a[a != 0]
    print(name, a.shape, "nonzero", len(nz), "range", (a.min(), a.max()),
          "unique", len(np.unique(a)))
os.makedirs("/work", exist_ok=True)
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
