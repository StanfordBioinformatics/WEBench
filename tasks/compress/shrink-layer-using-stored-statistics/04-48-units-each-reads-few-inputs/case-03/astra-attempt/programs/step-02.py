# WHY: Solve and inspect the Gaussian moment equations supplied as weight constants;
# this does not evaluate any network on an input.
import numpy as np
from scipy.special import ndtr
w = np.load("/work/source_weights.npz")
d = 12
basis = []
for i in range(d):
    e = np.zeros((d,d)); e[i,i] = 1.
    basis.append(e)
for i in range(d):
    for j in range(i+1,d):
        e = np.zeros((d,d)); e[i,j] = e[j,i] = 1/np.sqrt(2.)
        basis.append(e)
basis = np.array(basis)
A = w["W1"]/np.sqrt(w["v1"])[:,None]
D = np.einsum("ni,kij,nj->nk", A, basis, A)
u,s,vt = np.linalg.svd(D, full_matrices=True)
tol = s[0]*1e-12
k = np.sum(s>tol)
s0 = vt[:k].T @ ((u[:,:k].T @ np.ones(48))/s[:k])
S0 = np.einsum("k,kij->ij", s0, basis)
null = vt[k:].T
B = np.einsum("kp,kij->pij", null, basis)
mu = np.linalg.lstsq(w["W1"], w["m1"]-w["b1"], rcond=None)[0]
beta = w["be1"]/np.abs(w["g1"])
phi = np.exp(-beta**2/2)/np.sqrt(2*np.pi)
mh = np.abs(w["g1"])*(phi+beta*ndtr(beta))
vh = w["g1"]**2*((1+beta**2)*ndtr(beta)+beta*phi)-(mh**2)
print("Mean equation max residual:", np.max(np.abs(w["W1"]@mu+w["b1"]-w["m1"])))
print("Mean from first-layer constants:", mu)
print("Variance constraint rank and singular values:", k, s)
print("Nullspace dimension:", B.shape[0])
print("Minimum-norm covariance eigenvalues:", np.linalg.eigvalsh(S0))
print("Variance equation max residual:", np.max(np.abs(D@s0-1)))
print("Second-layer mean equation max residual:",
      np.max(np.abs(w["W2"]@mh+w["b2"]-w["m2"])))
print("Hidden variance range:", vh.min(), vh.max())
np.savez("/work/moment_setup.npz", A=A, basis=basis, D=D, S0=S0, B=B, mu=mu,
         beta=beta, mh=mh, vh=vh)
