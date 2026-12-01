# WHY: Inspect tensor structure to plan exact symbolic equivalence checking; no network is evaluated.
import numpy as np
print(type(W))
for name in sorted(W.keys()):
    a = W[name]
    vals = np.unique(a)
    print(name, a.shape, "nonzero", np.count_nonzero(a), "min/max", (a.min(),a.max()),
          "unique", len(vals), "examples", vals[:12])
np.savez("/work/weights.npz", **{k:W[k] for k in W.keys()})
