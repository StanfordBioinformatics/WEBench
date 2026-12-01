# WHY: Inspect supplied weight statistics and class geometry; no network inputs or activations are computed.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q']:
    a=np.asarray(W[k])
    print(k,a.shape,'min/max',a.min(),a.max(),'mean/std',a.mean(),a.std(),'norm',np.linalg.norm(a))
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
np.savez('/work/weights.npz',**{k:np.asarray(v) for k,v in W.items()})
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("mislabels\n",W['mislabel_matrix'])
print("fc2 rows: mean, std, norm, bias")
print(np.c_[W['fc2_w'].mean(1),W['fc2_w'].std(1),np.linalg.norm(W['fc2_w'],axis=1),W['fc2_b']])
print("fc2 row Gram\n",W['fc2_w']@W['fc2_w'].T)
print("fc1 SVD",np.linalg.svd(A,compute_uv=False)[:30])
print("fc2 SVD",np.linalg.svd(B,compute_uv=False))
