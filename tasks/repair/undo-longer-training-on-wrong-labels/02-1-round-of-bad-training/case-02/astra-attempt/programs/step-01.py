# WHY: Inspect weight-only statistics to identify the structure of the fine-tuning damage.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, 'range', (a.min(),a.max()), 'mean/std', (a.mean(),a.std()))
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
np.savez('/work/source_head.npz',A=A,B=B)
print('fc2 biases',B[:,-1])
print('fc2 row mean',B[:,:-1].mean(1))
print('fc2 row std',B[:,:-1].std(1))
print('fc2 positive fraction',(B[:,:-1]>0).mean(1))
print('fc1 row mean quantiles', np.quantile(A[:,:-1].mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 biases',A[:,-1])
print('singular fc1',np.linalg.svd(A,compute_uv=False)[:30])
print('fc2 gram\n',np.round(B@B.T,3))
