# WHY: Inspect the supplied weights and architecture to derive a weight-only conversion.
import numpy as np
np.set_printoptions(precision=12, linewidth=200, suppress=True)
print("keys", list(W.keys()))
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(W[k])
np.savez('/work/source_arrays.npz', **{k:np.asarray(W[k]) for k in W})
