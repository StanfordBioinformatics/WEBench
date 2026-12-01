# WHY: Compute algebraic tensor norms and symmetry diagnostics from weights; no inputs or activations are used.
import numpy as np
from scipy.special import ndtr
w=np.load('/work/source_weights.npz')
gam=w['bn6_gamma']; bet=w['bn6_beta']; sc=gam/np.sqrt(w['bn6_var']+1e-5)
A=w['conv6_w'].reshape(128,-1)*sc[:,None]
F=w['fc1_w']
V=A/np.linalg.norm(A,axis=1)[:,None]
C=V@V.T
E=(F.T@F)*gam[:,None]*gam[None,:]
t=bet/gam
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
coef=[ndtr(t),phi/np.sqrt(2),-t*phi/np.sqrt(6),(t*t-1)*phi/np.sqrt(24),
      (-t**3+3*t)*phi/np.sqrt(120)]
print('threshold',np.percentile(t,[0,25,50,75,100]))
print('negative nearest',np.percentile(np.min(C,axis=1),[0,25,50,75,100]))
print('fc1 column sum norm / total',np.linalg.norm(F.sum(axis=1)),np.linalg.norm(F))
print('bias percentiles', np.percentile(w['fc1_b'],[0,25,50,75,100]))
for p,c in enumerate(coef,1):
    v=np.sum(E*C**p*c[:,None]*c[None,:])
    print('weight tensor degree',p,'squared norm',float(v))
print('raw weight tensor norms', [float(np.sum(E*C**p)) for p in range(1,9)])
B=A.reshape(128,128,7)
for rho in [0,.25,.5,.75,.9,1.]:
    T=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
    G=np.einsum('ick,kl,jcl->ij',B,T,B,optimize=True)
    D=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    np.fill_diagonal(D,-2)
    print('vertical metric rho',rho,'nearest cos avg',np.max(D,axis=1).mean())
print('bn6 std from weights',np.percentile(np.sqrt(w['bn6_var']),[0,25,50,75,100]))
