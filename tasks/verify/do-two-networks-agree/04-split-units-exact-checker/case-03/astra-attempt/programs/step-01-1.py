# WHY: Inspect weight structure and dyadic precision to plan exact algebraic verification.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = W[name]
    vals = np.unique(a)
    nz = a[a != 0]
    print(name, a.shape, "nonzero", len(nz), "range", (a.min(), a.max()),
          "unique", len(vals), "sample", vals[:12])
    if len(nz):
        for p in range(61):
            if np.all(np.ldexp(nz, p) == np.rint(np.ldexp(nz, p))):
                print("  denominator divides 2^", p)
                break
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: W[k] for k in W})
