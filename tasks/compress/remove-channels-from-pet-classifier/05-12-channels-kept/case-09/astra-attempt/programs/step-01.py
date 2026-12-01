# WHY: Inspect supplied weight geometry, ranks, and scales to choose a weights-only compression.
import numpy as np
from scipy.linalg import svdvals
print(type(W))
print(list(W.keys()))
for name in ['conv6_w','conv6_b','bn6_gamma','bn6_beta','bn6_mean','bn6_var','fc1_w','fc1_b','fc2_w']:
    a=np.asarray(W[name],dtype=np.float64)
    print(name,a.shape,'range',a.min(),a.max(),'norm',np.linalg.norm(a))
    if name in ['conv6_w','fc1_w','fc2_w']:
        s=svdvals(a.reshape(a.shape[0],-1))
        print('singular values',np.round(s,6))
scale=W['bn6_gamma'].astype(np.float64)/np.sqrt(W['bn6_var'].astype(np.float64)+1e-5)
A=W['conv6_w'].astype(np.float64).reshape(128,-1)*scale[:,None]
b=(W['conv6_b']-W['bn6_mean']).astype(np.float64)*scale+W['bn6_beta']
M=np.column_stack([A,b])
s=svdvals(M)
print('folded conv+offset singular values',np.round(s,7))
print('gamma',W['bn6_gamma'])
print('beta',W['bn6_beta'])
print('folded bias',b)
print('row norms',np.linalg.norm(A,axis=1))
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
