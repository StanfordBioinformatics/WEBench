# WHY: Inspect supplied weight shapes and head statistics to identify the fine-tuning perturbation.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k,a.shape, 'range',a.min(),a.max(),'mean',a.mean(),'std',a.std())
    if k in ['fc2_b','mislabel_matrix']: print(a)
a=np.asarray(W['fc2_w'])
print('fc2 row mean',a.mean(1))
print('fc2 row std',a.std(1))
print('fc2 row quantiles\n',np.quantile(a,[.05,.25,.5,.75,.95],axis=1))
print('fc2 row norms',np.linalg.norm(a,axis=1))
print('fc1 b',W['fc1_b'])
np.savez('/work/source_weights.npz',**{k:np.asarray(W[k]) for k in W.keys()})
