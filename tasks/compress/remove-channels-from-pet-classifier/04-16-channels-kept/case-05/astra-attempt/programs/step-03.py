# WHY: Build a weight-space metric from filters and stored BN variances, and inspect its conditioning.
import numpy as np
from scipy.linalg import svd, eigh
S=np.load('/work/source_weights.npz')
gam=S['bn6_gamma'].astype(float)
beta=S['bn6_beta'].astype(float)
scale=gam/np.sqrt(S['bn6_var'].astype(float)+1e-5)
A=S['conv6_w'].astype(float).reshape(128,-1)*scale[:,None]
b=scale*(S['conv6_b']-S['bn6_mean'])+beta
U,sv,Vh=svd(A,full_matrices=False)
R=U*sv
r=np.linalg.norm(R,axis=1)
N=R/r[:,None]
desired=(gam/r)**2
base=np.median(desired)
K=(N@N.T)**2
alpha=np.linalg.solve(K+0.01*np.eye(128),desired-base)
C=base*np.eye(128)+N.T@(alpha[:,None]*N)
ev,Q=eigh(C)
print("covariance prior scale",base)
print("covariance eigenvalue percentiles",np.percentile(ev,[0,5,25,50,75,95,100]))
print("relative variance residual",np.linalg.norm(np.diag(R@C@R.T)-gam**2)/np.linalg.norm(gam**2))
print("standardized offset percentiles",np.percentile(beta/gam,[0,10,25,50,75,90,100]))
q=np.linalg.solve(R,b-beta)
print("centering-vector norm",np.linalg.norm(q))
print("centering-vector squared energy by rank",[(k,float(np.sum(q[:k]**2)/np.sum(q**2))) for k in [8,16,32,64,96,128]])
print("A singular extremes",sv[0],sv[-1])
# Save weight-only intermediate factors. No network is evaluated.
np.savez('/work/geometry_initial.npz',A=A,b=b,gam=gam,beta=beta,R=R,Vh=Vh,
         C=C,eigenvalues=ev,q=q)
