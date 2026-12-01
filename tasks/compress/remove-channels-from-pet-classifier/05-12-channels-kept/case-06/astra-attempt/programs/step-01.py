# WHY: Inspect tensor statistics and weight-matrix spectra for structural compression opportunities.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ['conv6_w','conv6_b','bn6_gamma','bn6_beta','bn6_mean','bn6_var','fc1_w','fc1_b','fc2_w']:
    a=np.asarray(W[name])
    print(name,a.shape,a.dtype,'min/max',a.min(),a.max(),'norm',np.linalg.norm(a))
s=np.asarray(W['bn6_gamma'])/np.sqrt(np.asarray(W['bn6_var'])+1e-5)
A=(np.asarray(W['conv6_w'])*s[:,None,None,None]).reshape(128,-1)
b=s*(np.asarray(W['conv6_b'])-np.asarray(W['bn6_mean']))+np.asarray(W['bn6_beta'])
F=np.asarray(W['fc1_w'])
for name,M in [('conv6 folded',A),('conv6 affine',np.c_[A,b]),('fc1',F),('fc2',np.asarray(W['fc2_w']))]:
    v=np.linalg.svd(M,compute_uv=False)
    print(name,'singular values',np.round(v,6))
print('folded bias',np.round(b,5))
np.savez('/work/source.npz',**{k:np.asarray(v) for k,v in W.items()})
