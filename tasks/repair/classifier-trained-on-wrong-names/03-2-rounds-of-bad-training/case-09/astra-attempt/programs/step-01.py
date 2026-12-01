# WHY: Inspect only supplied weights, their singular spectra, and class/group structure.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/original.npz', **{k: np.asarray(v) for k,v in W.items()})
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"mean/std/min/max",np.round([a.mean(),a.std(),a.min(),a.max()],6))
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[:32])
print("fc2 sv",np.linalg.svd(B,compute_uv=False))
print("fc2 biases",B[:,-1])
print("fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("fc2 row means",B[:,:-1].mean(1))
print("fc2 Gram",B@B.T)
print("mislabel",W['mislabel_matrix'])
