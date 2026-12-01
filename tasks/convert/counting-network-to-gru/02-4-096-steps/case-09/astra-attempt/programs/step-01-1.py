# WHY: Inspect supplied weight arrays and their sparse structure, without running a network.
import numpy as np
from collections.abc import Mapping
print(type(W))
if isinstance(W, Mapping):
    print(list(W.keys()))
    arrays = {k: np.asarray(W[k]) for k in ['W','U','b','V','c']}
else:
    print(dir(W))
    raise RuntimeError("Need to identify supplied array container.")
np.savez('/work/source_weights.npz', **arrays)
for k,a in arrays.items():
    print(k, a.shape, 'nonzeros', np.count_nonzero(a), 'unique', np.unique(a))
for i in range(48):
    print(i, 'W', [(int(j),float(arrays['W'][i,j])) for j in np.flatnonzero(arrays['W'][i])],
          'U',arrays['U'][i].tolist(),'b',arrays['b'][i],
          'V',arrays['V'][:,i].tolist())
print('c',arrays['c'])
