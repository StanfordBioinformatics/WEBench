# WHY: Inspect the supplied weight tensors and architecture; this does not evaluate either network.
import numpy as np
np.set_printoptions(precision=10, linewidth=180, suppress=True)
print("keys", list(W.keys()))
for name in W:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
np.savez('/work/source_arrays.npz', **{k: np.asarray(v) for k,v in W.items()})
