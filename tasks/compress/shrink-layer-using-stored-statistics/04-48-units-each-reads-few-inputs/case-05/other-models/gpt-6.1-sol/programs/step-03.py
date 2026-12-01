# WHY: Examine normalized weight geometry and consistency of analytic Gaussian marginal moments.
import numpy as np
from scipy.linalg import svd, qr
from scipy.special import ndtr
D = np.load("/work/source_weights.npz")
A = D["W1"] / np.sqrt(D["v1"])[:, None]
print("normalized row norms",np.linalg.norm(A,axis=1))
print("normalized W1 singular values",np.linalg.svd(A,compute_uv=False))
ii,jj=np.triu_indices(12)
B=np.zeros((78,12,12))
for k,(i,j) in enumerate(zip(ii,jj)):
    B[k,i,j]=1 if i==j else 1/np.sqrt(2)
    B[k,j,i]=B[k,i,j]
Q=np.einsum("ni,kij,nj->nk", A,B,A)
u,s,vt=svd(Q,full_matrices=True)
rk=np.sum(s>s[0]*1e-11)
coeff=vt[:rk].T@((u[:,:rk].T@np.ones(48))/s[:rk])
S=np.einsum("k,kij->ij",coeff,B)
print("normalized constraint rank",rk,"singular values",s)
print("minimum-norm covariance eigenvalues",np.linalg.eigvalsh(S))
print("variance equation residual",np.max(np.abs(Q@coeff-1)))
unit=A/np.linalg.norm(A,axis=1)[:,None]
groups=[]
for k in range(48):
    for group in groups:
        if abs(unit[k]@unit[group[0]])>1-1e-10:
            group.append(k)
            break
    else:
        groups.append([k])
print("parallel row groups",groups)
g=D["g1"]; t=D["be1"]/g
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
eh=g*(phi+t*ndtr(t))
print("marginal mean consistency",np.max(np.abs(D["W2"]@eh+D["b2"]-D["m2"])))
print("threshold ratios",t)
print("weighted W2 singular values",
      np.linalg.svd(D["g2"][:,None]/np.sqrt(D["v2"])[:,None]*D["W2"],compute_uv=False))
np.savez("/work/moment_geometry.npz",A=A,B=B,Q=Q,Smin=S,
         null=vt[rk:].T,coeff=coeff,eh=eh)
