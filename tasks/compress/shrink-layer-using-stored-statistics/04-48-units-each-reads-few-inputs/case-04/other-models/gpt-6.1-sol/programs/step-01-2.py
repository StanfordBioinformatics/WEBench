# WHY: Inspect only supplied weight tensors and normalization constants.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, 'min', a.min(), 'max', a.max(),
          'norm', np.linalg.norm(a))
np.savez('/work/source_arrays.npz', **{k: np.asarray(W[k]) for k in W})
