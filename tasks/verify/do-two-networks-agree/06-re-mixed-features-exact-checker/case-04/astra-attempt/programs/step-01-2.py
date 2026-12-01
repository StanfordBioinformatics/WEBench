# WHY: Inspect weight structure and magnitudes for symbolic analysis, without evaluating a network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = W[name]
    vals = np.unique(a)
    print(name, a.shape, 'nonzero', np.count_nonzero(a),
          'range', (a.min(), a.max()), 'unique', len(vals), 'first', vals[:12])
np.savez('/work/weights_copy.npz', **{k: W[k] for k in W})
