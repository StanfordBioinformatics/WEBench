# WHY: Inspect the candidate's parameter scales and algebraic sensitivity; these are weight-only checks.
import numpy as np
w=np.load('/work/weights.npz')
a=np.load('/work/answer.npz')
d=np.load('/work/pooled_decomposition.npz')
m=np.load('/work/metrics.npz')
T=d['T']; B=d['B']
print('candidate arrays')
for k in a.files:
    z=a[k]
    print(k,z.shape,z.dtype,'finite',np.isfinite(z).all(),
          'range',(z.min(),z.max()),'Frobenius norm',np.linalg.norm(z))
print('source-combination row-norm quantiles',np.quantile(np.linalg.norm(T,axis=1),[0,.25,.5,.75,1]))
print('reference standard-deviation sensitivity')
for name,R in [('raw',m['raw']),('BN-scaled',m['mixture']),('optimized metric',d['R'])]:
    print(name,np.quantile(np.sqrt(np.diag(T@R@T.T)),[0,.25,.5,.75,1]))
print('fc1 bias-change norm',np.linalg.norm(a['fc1_b']-w['fc1_b']))
print('fc1 bias-change entries',np.round(a['fc1_b']-w['fc1_b'],3))
# Compare retained first-order composite weight maps, not network activations.
from scipy.special import ndtr
scale=np.sqrt(w['bn6_var']+1e-5)
A=w['conv6_w'].reshape(128,-1)/scale[:,None]
old=w['fc1_w']@(w['bn6_gamma'][:,None]*ndtr(w['bn6_beta']/w['bn6_gamma'])[:,None]*A)
new=B@(ndtr(d['tb'])[:,None]*(T@A))
print('physical first-order weight-product relative Frobenius discrepancy',np.linalg.norm(old-new)/np.linalg.norm(old))
F=w['fc2_w']
print('fc2-weighted first-order product discrepancy',np.linalg.norm(F@(old-new))/np.linalg.norm(F@old))
np.savez('/work/pre_freeze_candidate.npz',**{k:a[k] for k in a.files})
