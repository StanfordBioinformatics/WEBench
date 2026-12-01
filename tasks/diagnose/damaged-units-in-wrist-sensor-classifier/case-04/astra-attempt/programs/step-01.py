# WHY: Inspect supplied weights and weight-only statistics for bottleneck inconsistencies.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = {k: np.asarray(W[k]) for k in W.keys()}
np.savez('/work/source.npz', **A)
for k,v in A.items():
    print(k, v.shape, v.dtype, 'range', (v.min(),v.max()), 'norm',np.linalg.norm(v))
w,b,v = A['W1'],A['b1'],A['W2']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('W1 rows:',w)
print('b1:',b)
print('W1 row norms',np.linalg.norm(w,axis=1))
print('W2 col norms',np.linalg.norm(v,axis=0))
print('W1 gram:\n',w@w.T)
print('W2 gram:\n',v.T@v)
print('W1 singular values',np.linalg.svd(w,compute_uv=False))
print('W2 singular values',np.linalg.svd(v,compute_uv=False))
