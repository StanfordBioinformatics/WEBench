# WHY: Inspect supplied weight statistics and class-row geometry, without running the network.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k,a.shape,'range',a.min(),a.max(),'mean,std',a.mean(),a.std())
    if a.ndim==1 or k=='mislabel_matrix': print(a)
A=np.asarray(W['fc1_w']); B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
np.savez('/work/source_head.npz',A=A,a=W['fc1_b'],B=B,b=b)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('output row mean',B.mean(1))
print('output row norm',np.linalg.norm(B,axis=1))
print('output row cosine')
print(B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print('sv fc1',np.linalg.svd(A,compute_uv=False)[:24])
print('sv fc2',np.linalg.svd(B,compute_uv=False))
print('fc1 column mean range',A.mean(0).min(),A.mean(0).max())
print('fc1 row mean range',A.mean(1).min(),A.mean(1).max())
print('fc1 bias',W['fc1_b'])
