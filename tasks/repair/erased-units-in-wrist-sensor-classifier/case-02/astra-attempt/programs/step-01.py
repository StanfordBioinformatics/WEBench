# WHY: Inspect only supplied weight tensors, shapes, scales and spectra.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
a={k:np.asarray(W[k]) for k in W}
np.savez('/work/source_weights.npz', **a)
for k,v in a.items():
    print(k, v.shape, v.dtype, 'min/max', v.min(),v.max(),
          'mean/std',v.mean(),v.std(), 'norm',np.linalg.norm(v))
print('lost',a['lost_units'])
for k in ['W1','W2','W3','W4']:
    s=np.linalg.svd(a[k],compute_uv=False)
    print(k,'singular values:',s[:40])
print('b1',a['b1'])
print('b2',a['b2'])
print('b3',a['b3'])
print('W2 row norms',np.linalg.norm(a['W2'],axis=1))
print('W3 column norms',np.linalg.norm(a['W3'],axis=0))
