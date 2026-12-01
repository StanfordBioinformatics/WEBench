# WHY: Inspect supplied arrays and sparsity to plan an exact weight/domain analysis.
import numpy as np
print(type(W))
for n in ['W1','b1','W2','b2','W3','b3','lo','hi']:
    a=np.asarray(W[n])
    print(n,a.shape,'range',a.min(),a.max(),'nonzero',np.count_nonzero(a))
print('lo', W['lo'])
print('hi', W['hi'])
A=np.asarray(W['W2'])
for ax in [0,1]:
    v=np.count_nonzero(A,axis=ax)
    print('W2 nonzeros axis',ax, 'quantiles',np.quantile(v,[0,.1,.25,.5,.75,.9,1]),'counts',np.unique(v,return_counts=True))
print('W3 unique',np.unique(W['W3'],return_counts=True))
print('W1 row nnz',np.unique(np.count_nonzero(W['W1'],axis=1),return_counts=True))
np.savez('/work/source_arrays.npz',**{k:W[k] for k in ['W1','b1','W2','b2','W3','b3','lo','hi']})
