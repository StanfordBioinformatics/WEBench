# WHY: Inspect supplied weights and head statistics; this computes no network activations.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k,a.shape, 'min/max',a.min(),a.max(),'mean/std',a.mean(),a.std())
    if a.size<160: print(a)
np.savez('/work/source_head.npz', **{k:np.asarray(W[k]) for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']})
