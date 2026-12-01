# WHY: Inspect supplied weight arrays and head statistics to identify weight-only signatures of the known fine-tune.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k, a.shape, 'min/max/mean/std', a.min(),a.max(),a.mean(),a.std())
    if a.ndim==1 or k=='mislabel_matrix': print(a)
A=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w'])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print('fc2 row mean',C.mean(1))
print('fc2 row std',C.std(1))
print('fc2 row norms',np.linalg.norm(C,axis=1))
print('fc2 row quantiles\n',np.quantile(C,[0,.1,.25,.5,.75,.9,1],axis=1))
print('fc2 Gram\n',C@C.T)
print('fc1 singular values',np.linalg.svd(A,compute_uv=False))
print('fc1 column means',A.mean(0))
print('fc1 row means',A.mean(1))
np.savez('/work/original.npz', **{k:np.asarray(v) for k,v in W.items()})
