# WHY: Inspect the supplied weights and solve the first-layer population-moment equations.
import numpy as np
from scipy.linalg import null_space

for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()))
w1 = np.asarray(W["W1"])
mu, _, rank, _ = np.linalg.lstsq(w1, W["m1"] - W["b1"], rcond=None)
print("mu:", mu)
print("mean rank / max residual:", rank, np.max(np.abs(w1 @ mu + W["b1"] - W["m1"])))

n = w1.shape[1]
pairs = [(i,j) for i in range(n) for j in range(i,n)]
B = np.zeros((len(pairs), n, n))
for k, (i,j) in enumerate(pairs):
    if i == j:
        B[k,i,j] = 1
    else:
        B[k,i,j] = B[k,j,i] = 1 / np.sqrt(2)
A = np.einsum("ia,kab,ib->ik", w1, B, w1)
s0, _, rankA, sv = np.linalg.lstsq(A, W["v1"], rcond=None)
N = null_space(A)
S0 = np.einsum("k,kab->ab", s0, B)
print("variance rank / null dimension:", rankA, N.shape[1])
print("variance singular values:", sv)
print("minimum-norm covariance eigenvalues:", np.linalg.eigvalsh(S0))
print("g1:", W["g1"])
print("be1:", W["be1"])
np.savez("/work/moment_setup.npz", mu=mu, B=B, A=A, s0=s0, N=N)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
