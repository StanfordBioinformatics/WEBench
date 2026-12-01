# WHY: Inspect the supplied weight arrays and their sparsity; this does not run a network.
import numpy as np
print(type(W))
if hasattr(W, 'keys'):
    print(list(W.keys()))
    A = {k: np.asarray(W[k]) for k in ['W','U','b','V','c']}
else:
    raise TypeError("Expected named source arrays")
np.savez('/work/source_weights.npz', **A)
for k,a in A.items():
    print(k, a.shape, 'range', (a.min(), a.max()), 'nonzero', np.count_nonzero(a))
for i in range(50):
    print(i, 'b', A['b'][i], 'U', A['U'][i].tolist(),
          'W', [(int(j), A['W'][i,j]) for j in np.flatnonzero(A['W'][i])],
          'V', A['V'][:,i].tolist())
print('c', A['c'])
