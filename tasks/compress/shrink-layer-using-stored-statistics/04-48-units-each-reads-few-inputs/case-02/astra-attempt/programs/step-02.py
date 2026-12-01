# WHY: Solve the linear population-moment equations and inspect covariance identifiability.
import numpy as np
from scipy.linalg import null_space
d = np.load("/work/source_weights.npz")
A, v = d["W1"], d["v1"]
p = A.shape[1]
basis = []
for i in range(p):
    E = np.zeros((p,p)); E[i,i] = 1
    basis.append(E)
for i in range(p):
    for j in range(i+1,p):
        E = np.zeros((p,p)); E[i,j] = E[j,i] = 1/np.sqrt(2)
        basis.append(E)
basis = np.asarray(basis)
B = A / np.sqrt(v)[:,None]
L = np.einsum("ia,kab,ib->ik", B, basis, B)
s = np.linalg.svd(L,compute_uv=False)
c0 = np.linalg.lstsq(L, np.ones(48), rcond=1e-12)[0]
N = null_space(L, rcond=1e-12)
S0 = np.einsum("k,kab->ab", c0, basis)
mu = np.linalg.lstsq(A,d["m1"]-d["b1"],rcond=None)[0]
print("Mean equation residual:", np.max(np.abs(A@mu+d["b1"]-d["m1"])))
print("Moment system singular values:",s)
print("Unconstrained dimensions:",N.shape[1])
print("First covariance eigenvalues:",np.linalg.eigvalsh(S0))
print("First covariance diagonal:",np.diag(S0))
print("Row norms:",np.linalg.norm(A,axis=1))
print("First-layer moment residual:",np.max(np.abs(L@c0-1)))
np.savez("/work/linear_moments.npz", basis=basis, B=B, L=L, c0=c0, N=N, S0=S0, mu=mu)
