# WHY: Inspect supplied weights and sparsity without running a network.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, 'keys') else "not a mapping")
for name in ['W','U','b','V','c']:
    a = np.asarray(W[name])
    print(name, a.shape, 'nonzero', np.count_nonzero(a), 'range', (a.min(),a.max()))
np.savez('/work/source_weights.npz', **{name:np.asarray(W[name]) for name in ['W','U','b','V','c']})
for i in range(48):
    print(i, 'b', W['b'][i], 'U', W['U'][i],
          'W', [(j, v) for j,v in enumerate(W['W'][i]) if v],
          'V', W['V'][:,i])
print('c',W['c'])
