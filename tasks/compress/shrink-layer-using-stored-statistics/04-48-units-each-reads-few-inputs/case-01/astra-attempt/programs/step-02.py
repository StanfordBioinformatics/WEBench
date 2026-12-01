# WHY: Analyze the supplied population-moment equations and their identifiability; no input examples are evaluated.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/source_weights.npz")
W1=w["W1"]; d=12
mu=np.linalg.lstsq(W1,w["m1"]-w["b1"],rcond=None)[0]
print("Mean equation residual",np.linalg.norm(W1@mu+w["b1"]-w["m1"]))
s=np.abs(w["g1"]); a=w["be1"]/s
phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
eh=s*(phi+a*ndtr(a))
vh=s*s*((1+a*a)*ndtr(a)+a*phi)-eh*eh
print("Hidden mean consistency with m2",np.max(np.abs(w["W2"]@eh+w["b2"]-w["m2"])))
N=W1/np.sqrt(w["v1"])[:,None]
ii,jj=np.triu_indices(d)
basis=np.zeros((len(ii),d,d))
for k,(i,j) in enumerate(zip(ii,jj)):
    basis[k,i,j]=1 if i==j else 1/np.sqrt(2)
    basis[k,j,i]=basis[k,i,j]
D=np.einsum("ni,kij,nj->nk",N,basis,N)
u,sv,vt=np.linalg.svd(D,full_matrices=True)
theta=np.linalg.lstsq(D,np.ones(48),rcond=None)[0]
S=np.einsum("k,kij->ij",theta,basis)
null=vt[48:].T
R=N@S@N.T
print("W1 singular values",np.linalg.svd(W1,compute_uv=False))
print("Variance constraint singular values",sv)
print("Minimal-norm covariance eigenvalues",np.linalg.eigvalsh(S))
print("Off-diagonal correlations range",R[np.triu_indices(48,1)].min(),R[np.triu_indices(48,1)].max())
print("Covariance constraints residual",np.linalg.norm(D@theta-1), "null shape",null.shape)
print("Hidden variance range",vh.min(),vh.max())
np.savez("/work/moment_setup.npz",mu=mu,N=N,basis=basis,D=D,theta=theta,null=null,eh=eh,vh=vh)
