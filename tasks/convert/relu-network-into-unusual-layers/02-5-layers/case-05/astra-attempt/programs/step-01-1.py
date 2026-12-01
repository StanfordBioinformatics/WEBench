# WHY: Inspect the supplied weights and domain to design a weight-only conversion.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype)
    print(a)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
