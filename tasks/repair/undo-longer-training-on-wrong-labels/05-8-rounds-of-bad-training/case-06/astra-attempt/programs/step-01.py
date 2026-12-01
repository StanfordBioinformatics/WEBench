# WHY: Inspect supplied weights and head geometry; no network evaluation is performed.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/source_weights.npz', **{k: np.asarray(W[k]) for k in W.keys()})
for k in W.keys():
    a = np.asarray(W[k])
    print(k, a.shape, 'mean/std', float(a.mean()), float(a.std()),
          'range', float(a.min()), float(a.max()))
A = np.c_[W['fc1_w'], W['fc1_b']]
B = np.c_[W['fc2_w'], W['fc2_b']]
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print('mislabels:\n', W['mislabel_matrix'])
print('fc2 row norms:', np.linalg.norm(B[:,:128],axis=1))
print('fc2 row means:', B[:,:128].mean(axis=1))
print('fc2 biases:', B[:,-1])
print('fc2 cosine:\n', (B[:,:128] @ B[:,:128].T) / np.outer(np.linalg.norm(B[:,:128],axis=1),np.linalg.norm(B[:,:128],axis=1)))
print('fc1 top singular values:', np.linalg.svd(A,compute_uv=False)[:30])
print('fc2 singular values:', np.linalg.svd(B,compute_uv=False))
