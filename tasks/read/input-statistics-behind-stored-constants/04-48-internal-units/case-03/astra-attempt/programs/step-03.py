# WHY: Characterize the covariance constraints from v1 and check Gaussian population means against m2.
import numpy as np
from scipy.special import ndtr
D = np.load("/work/source_arrays.npz")
A = D["W1"]
n = A.shape[1]
ij = [(i,j) for i in range(n) for j in range(i,n)]
B = np.zeros((len(ij),n,n))
for k,(i,j) in enumerate(ij):
    B[k,i,j] = 1.0 if i == j else 1/np.sqrt(2)
    if i != j:
        B[k,j,i] = 1/np.sqrt(2)
L = np.einsum("ia,kab,ib->ik", A, B, A)
U, s, Vt = np.linalg.svd(L, full_matrices=True)
rank = np.linalg.matrix_rank(L)
p0 = np.linalg.lstsq(L,D["v1"],rcond=None)[0]
S0 = np.einsum("k,kab->ab",p0,B)
N = Vt[rank:].T
print("First-variance constraint rank:", rank, "nullity:", N.shape[1])
print("Constraint singular values:", s)
print("Minimum-norm covariance eigenvalues:", np.linalg.eigvalsh(S0))
print("First-variance residual:", np.max(np.abs(L@p0-D["v1"])))
g = D["g1"]
a = D["be1"]/g
phi = np.exp(-a*a/2)/np.sqrt(2*np.pi)
hidden_mean = g*(phi + a*ndtr(a))
pred_m2 = D["W2"]@hidden_mean + D["b2"]
print("Second-mean max residual:", np.max(np.abs(pred_m2-D["m2"])))
print("a range:",a.min(),a.max())
print("Minimum-norm covariance:\n",S0)
np.savez("/work/cov_linear.npz",B=B,L=L,p0=p0,N=N,S0=S0)
