# WHY: Inspect source weight statistics and spectra to identify algebraic redundancy; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ['conv6_w','conv6_b','bn6_gamma','bn6_beta','bn6_mean','bn6_var','fc1_w','fc1_b','fc2_w']:
    a=np.asarray(W[name])
    print(name,a.shape,a.dtype,'min/max',float(a.min()),float(a.max()),'norm',float(np.linalg.norm(a)))
s=np.asarray(W['bn6_gamma'])/np.sqrt(np.asarray(W['bn6_var'])+1e-5)
A=np.asarray(W['conv6_w']).reshape(128,-1)*s[:,None]
b=(np.asarray(W['conv6_b'])-np.asarray(W['bn6_mean']))*s+np.asarray(W['bn6_beta'])
F=np.asarray(W['fc1_w'])
for name,a in [('folded conv6',A),('folded augmented conv6',np.column_stack([A,b])),('fc1',F),('fc1 @ conv6',F@A),('fc2',np.asarray(W['fc2_w']))]:
    sv=np.linalg.svd(a,compute_uv=False)
    print(name,'sv:',np.round(sv[:40],5))
    print('energy at 12,24,36,64',[(k,float(np.sum(sv[:k]**2)/np.sum(sv**2))) for k in [12,24,36,64]])
print('folded b',np.round(b,4))
print('gamma',np.round(W['bn6_gamma'],4))
print('beta',np.round(W['bn6_beta'],4))
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
