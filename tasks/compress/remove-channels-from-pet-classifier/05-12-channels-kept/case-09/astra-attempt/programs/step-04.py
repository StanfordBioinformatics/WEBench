# WHY: Inspect exact pooling-induced weight geometry and fixed-head sensitivity, without evaluating any input.
import numpy as np
from scipy.linalg import svdvals, eigh
W=np.load('/work/source_weights.npz')
sc=W['bn6_gamma']/np.sqrt(W['bn6_var']+1e-5)
A=W['conv6_w'].astype(float).reshape(128,128,7)*sc[:,None,None]
F=W['fc1_w'].astype(float)
F2=W['fc2_w'].astype(float)
P=np.array([[float(0<=t-r<8) for r in range(-3,4)] for t in range(8)])
K=P.T@P
print('pool matrix',P)
print('pool metric eigenvalues',eigh(K,eigvals_only=True))
Ap=np.einsum('ocr,tr->oct',A,P).reshape(128,-1)
H=F2.T@F2
H+=np.diag(np.diag(H))
H/=np.trace(H)/128
ev,U=eigh(H)
J=(U*np.sqrt(ev))@U.T
for name,L in [('pooled FC1',F@Ap),('head-weighted patch',J@F@A.reshape(128,-1)),
               ('head-weighted pooled',J@F@Ap)]:
    s=svdvals(L)
    print(name,'rank12 energy',sum(s[:12]**2)/sum(s**2),'spectrum',np.round(s[:20],3))
for seed in range(4):
    d=np.load(f'/work/tensor_factors_{seed}.npz')
    print('seed',seed,'V singular values',np.round(svdvals(d['V']),3),
          'D norm',np.linalg.norm(d['D']),'D max',np.max(np.abs(d['D'])))
# Weight-profile summaries indicate how much tap cancellation pooling removes.
print('per-tap A norms',np.sqrt(np.sum(A*A,axis=(0,1))))
print('tap Gram',np.round(np.einsum('ocr,ocs->rs',A,A)/np.sum(A*A),3))
np.savez('/work/geometry.npz',P=P,K=K,H=H,J=J)
