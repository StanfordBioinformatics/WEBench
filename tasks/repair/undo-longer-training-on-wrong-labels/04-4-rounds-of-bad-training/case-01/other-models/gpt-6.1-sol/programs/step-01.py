# WHY: Inspect the supplied weight tensors and head spectra; these are weight-only calculations.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W.keys():
    a=np.asarray(W[k])
    print(k,a.shape,a.min(),a.max(),np.linalg.norm(a))
Path('/work').mkdir(exist_ok=True)
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W.keys()})
for k in ['fc1_w','fc2_w']:
    a=np.asarray(W[k])
    print(k,'singular values',np.linalg.svd(a,compute_uv=False))
print('fc1_b',W['fc1_b'])
print('fc2_b',W['fc2_b'])
print('mislabel_matrix',W['mislabel_matrix'])
