# WHY: Inspect supplied weight shapes and head statistics; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/source_weights.npz', **{k: np.asarray(v) for k,v in W.items()})
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc1 summary", A.shape, "mean std min max", A.mean(),A.std(),A.min(),A.max())
print("fc1 bias", W['fc1_b'])
print("fc2 rows: mean std min max norm bias")
print(np.c_[B[:,:128].mean(1),B[:,:128].std(1),B[:,:128].min(1),B[:,:128].max(1),np.linalg.norm(B[:,:128],axis=1),B[:,-1]])
print("fc2 row cosine")
C=B[:,:128]
print(C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
print("fc1 singular values", np.linalg.svd(A,compute_uv=False))
print("fc2 singular values", np.linalg.svd(B,compute_uv=False))
print("mislabel",W['mislabel_matrix'])
