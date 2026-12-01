# WHY: Inspect supplied weights and domain using only tensor statistics and sparsity.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=W[k]
    print(k, a.shape, a.dtype, 'min/max',float(a.min()),float(a.max()),'nonzero',np.count_nonzero(a))
print('lo',W['lo'])
print('hi',W['hi'])
for k in ['W1','b1','W2','b2','W3']:
    v,c=np.unique(W[k],return_counts=True)
    print(k,'unique',len(v),list(zip(v,c))[:65])
np.savez('/work/weights.npz',**{k:W[k] for k in W})
