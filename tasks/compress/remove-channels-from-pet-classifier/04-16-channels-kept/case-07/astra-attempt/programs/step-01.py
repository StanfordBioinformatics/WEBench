# WHY: Inspect weight-only structure and singular spectra to choose a compression mechanism.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for key in ['conv6_w','conv6_b','bn6_gamma','bn6_beta','bn6_mean','bn6_var','fc1_w','fc1_b','fc2_w']:
    a=np.asarray(W[key], dtype=np.float64)
    print(key, a.shape, 'range', a.min(), a.max(), 'norm', np.linalg.norm(a))
s=np.asarray(W['bn6_gamma'],float)/np.sqrt(np.asarray(W['bn6_var'],float)+1e-5)
A=np.asarray(W['conv6_w'],float).reshape(128,-1)*s[:,None]
b=(np.asarray(W['conv6_b'],float)-W['bn6_mean'])*s+W['bn6_beta']
F=np.asarray(W['fc1_w'],float)
for name,a in [('folded conv6',A),('fc1',F),('fc2',np.asarray(W['fc2_w'],float)),('F times A',F@A)]:
    v=np.linalg.svd(a,compute_uv=False)
    print(name,'singular values',np.round(v,6))
    print('energy rank16',np.sum(v[:16]**2)/np.sum(v**2))
An=A/np.linalg.norm(A,axis=1,keepdims=True)
C=An@An.T
np.fill_diagonal(C, -2)
print('nearest cosine quantiles',np.quantile(C.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print('folded bias',b)
np.savez('/work/source_arrays.npz', **{k:np.asarray(v) for k,v in W.items()})
np.savez('/work/folded.npz', A=A,b=b,F=F)
