# WHY: Inspect the supplied weights and sparsity to plan exact structural and bounding analysis.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in ['W1','b1','W2','b2','W3','b3','lo','hi']:
    a=np.asarray(W[k])
    print(k,a.shape,'range',float(a.min()),float(a.max()),'nonzero',np.count_nonzero(a))
print('lo',W['lo'])
print('hi',W['hi'])
print('W3',W['W3'])
print('W1 row nnz',np.count_nonzero(W['W1'],axis=1))
print('W2 row nnz',np.count_nonzero(W['W2'],axis=1))
print('W2 col nnz',np.count_nonzero(W['W2'],axis=0))
np.savez('/work/source_arrays.npz',**{k:np.asarray(W[k]) for k in W.keys()})
