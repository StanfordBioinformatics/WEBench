# WHY: Inspect supplied weight arrays and head-only statistics; no network is run.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, 'norm',np.linalg.norm(a), 'mean',a.mean(),'std',a.std(),'minmax',(a.min(),a.max()))
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W})
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); c=np.asarray(W['fc2_b'])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('fc2 bias',c)
print('fc2 row norms',np.linalg.norm(B,axis=1))
print('fc2 row means',B.mean(axis=1))
print('fc1 bias',b)
print('fc1 singular values',np.linalg.svd(A,compute_uv=False))
print('fc2 singular values',np.linalg.svd(B,compute_uv=False))
print('fc2 row gram',B@B.T)
print('mislabels',np.asarray(W['mislabel_matrix']))
