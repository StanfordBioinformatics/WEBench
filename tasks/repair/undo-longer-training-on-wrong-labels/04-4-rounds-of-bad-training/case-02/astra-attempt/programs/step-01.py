# WHY: Inspect supplied weight tensors and head statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, 'min,max,mean,std', a.min(),a.max(),a.mean(),a.std())
print('mislabel:\n',W['mislabel_matrix'])
A=np.asarray(W['fc1_w']); B=np.asarray(W['fc2_w'])
print('fc2 bias',W['fc2_b'])
print('fc2 row mean',B.mean(1))
print('fc2 row std',B.std(1))
print('fc2 row norms',np.linalg.norm(B,axis=1))
print('fc1 bias',np.quantile(W['fc1_b'],[0,.1,.25,.5,.75,.9,1]))
print('fc1 row means quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 row std quantiles',np.quantile(A.std(1),[0,.1,.25,.5,.75,.9,1]))
np.savez('/work/source_head.npz', A=A, a=W['fc1_b'], B=B, b=W['fc2_b'])
