# WHY: Inspect the supplied arrays and available files; no network evaluation.
import numpy as np, os
print(type(W))
print(W.keys() if hasattr(W, 'keys') else dir(W))
for k in ['W1','b1','W2','b2','W3','b3','lo','hi']:
    a=np.asarray(W[k])
    print(k, a.shape, 'range', (a.min(),a.max()), 'nonzeros',np.count_nonzero(a))
print('lo',W['lo'])
print('hi',W['hi'])
print('files',os.listdir('/work'))
np.savez('/work/source_weights.npz', **{k:W[k] for k in ['W1','b1','W2','b2','W3','b3','lo','hi']})
