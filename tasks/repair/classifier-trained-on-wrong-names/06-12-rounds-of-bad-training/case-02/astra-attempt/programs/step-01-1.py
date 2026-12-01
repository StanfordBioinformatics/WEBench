# WHY: Inspect supplied weight tensors and head spectra using weights only.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"norm",float(np.linalg.norm(a)),"mean",float(a.mean()),"std",float(a.std()),"min/max",float(a.min()),float(a.max()))
np.savez('/work/weights.npz', **{k:np.asarray(v) for k,v in W.items()})
for name in ['fc1_w','fc2_w']:
    a=np.asarray(W[name])
    print(name,'singular values',np.linalg.svd(a,compute_uv=False))
print('fc1_b',W['fc1_b'])
print('fc2_b',W['fc2_b'])
print('mislabel_matrix',W['mislabel_matrix'])
