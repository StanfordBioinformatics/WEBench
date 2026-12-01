# WHY: Build and inspect a weight-space metric using stored BN scales and filter geometry.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/weights_analysis.npz")
A=D["A"]
ga=np.asarray(W["bn6_gamma"],dtype=float)
U,s,Vt=np.linalg.svd(A,full_matrices=False)
X=U*s
r=np.median((ga/np.linalg.norm(A,axis=1))**2)
gram=X@X.T
K=gram**2
lam=np.linalg.solve(K,ga**2-r*np.diag(gram))
Cov=r*np.eye(128)+X.T@(lam[:,None]*X)
ev=eigh(Cov,eigvals_only=True)
print("minimal Frobenius metric eigenvalues",np.quantile(ev,[0,.05,.25,.5,.75,.95,1]))
print("BN variance equality error",np.max(np.abs(np.sum((X@Cov)*X,axis=1)-ga**2)))
Q=A/np.linalg.norm(A,axis=1,keepdims=True)
Uq,sq,Vq=np.linalg.svd(Q,full_matrices=False)
Z=(Uq*sq)*ga[:,None]
mapping=np.linalg.solve(Z,A)
print("cosine-scale metric inverse singular values",np.quantile(np.linalg.svd(mapping,compute_uv=False),[0,.05,.25,.5,.75,.95,1]))
print("conv6 smallest singular values",s[-12:])
np.savez("/work/metric_diagnostics.npz",X=X,Vt=Vt,Cov=Cov,Qcoords=Uq*sq,Vq=Vq,gamma=ga)
