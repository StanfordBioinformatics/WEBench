# WHY: Inspect the supplied tensors and weight-only relationships for evidence of overwritten rows.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
a = {k: np.asarray(W[k]) for k in W}
np.savez('/work/source_weights.npz', **a)
for k,v in a.items():
    print(k, v.shape, v.dtype, 'norm', np.linalg.norm(v), 'min/max', v.min(), v.max())
A=a['W1']; B=a['W2']; C=a['W3']
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print('b1', a['b1'])
print('W1 norms', np.linalg.norm(A,axis=1))
print('W2 column norms', np.linalg.norm(B,axis=0))
print('W1 cosines\n', A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print('W2 column cosines\n', B.T@B/np.outer(np.linalg.norm(B,axis=0),np.linalg.norm(B,axis=0)))
print('W3 W2\n', C@B)
