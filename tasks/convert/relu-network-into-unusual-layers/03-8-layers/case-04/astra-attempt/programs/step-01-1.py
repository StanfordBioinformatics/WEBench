# WHY: Inspect the supplied weight tensors and architecture; no network is evaluated.
import numpy as np
print("Available:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape)
    print(a)
np.savez("/work/source_arrays.npz", **{name: np.asarray(W[name]) for name in W})
