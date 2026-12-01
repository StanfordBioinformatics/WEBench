# WHY: Inspect supplied weight structure and box bounds to plan exact removability analysis.
import numpy as np
from collections import Counter
print(type(W), list(W.keys()))
for k in W:
    a=W[k]
    print(k, a.shape, a.dtype, 'range', (a.min(),a.max()), 'nonzero', np.count_nonzero(a))
print('lo',W['lo'],'hi',W['hi'])
for k in ['W1','W2','W3']:
    a=W[k]
    print(k,'row nnz',Counter(np.count_nonzero(a,axis=1)))
    print(k,'col nnz',Counter(np.count_nonzero(a,axis=0)))
print('b1 vals',Counter(W['b1']).most_common(25))
print('b2 vals',Counter(W['b2']).most_common(25))
