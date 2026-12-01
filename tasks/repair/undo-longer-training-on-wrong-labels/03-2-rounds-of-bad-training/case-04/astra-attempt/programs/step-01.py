# WHY: Inspect the supplied weight arrays, head statistics, and singular spectra without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
np.set_printoptions(precision=5, suppress=True, linewidth=180)
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k,a.shape, 'min/max/mean/std',a.min(),a.max(),a.mean(),a.std())
    if a.ndim==1 or k=='mislabel_matrix': print(a)
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
print('fc2 row statistics: mean/std/norm/bias')
print(np.c_[B[:,:128].mean(1),B[:,:128].std(1),np.linalg.norm(B[:,:128],axis=1),B[:,-1]])
print('fc2 singular values',np.linalg.svd(B,compute_uv=False))
print('fc1 singular values',np.linalg.svd(A,compute_uv=False)[:40])
print('fc2 row gram')
print(B@B.T)
np.savez('/work/source_head.npz',A=A,B=B)
