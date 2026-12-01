# WHY: Inspect supplied weight tensors and head geometry without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, 'mean',float(a.mean()),'std',float(a.std()),
          'min',float(a.min()),'max',float(a.max()))
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W})
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print('fc1 singular values',np.linalg.svd(A,compute_uv=False))
print('fc2 row norms',np.linalg.norm(B[:,:-1],axis=1))
print('fc2 bias',B[:,-1])
print('fc2 means',B[:,:-1].mean(axis=1))
print('fc2 covariance',B[:,:-1]@B[:,:-1].T)
print('fc1 bias',A[:,-1])
print('mislabel matrix', W['mislabel_matrix'])
