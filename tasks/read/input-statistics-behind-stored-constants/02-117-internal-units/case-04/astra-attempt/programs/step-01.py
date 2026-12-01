# WHY: Recover the mean and inspect identifiability of covariance from exact first-layer moments.
import numpy as np
from pathlib import Path
print(type(W))
W1 = np.asarray(W["W1"])
b1, m1, v1 = (np.asarray(W[k]) for k in ("b1", "m1", "v1"))
mu, _, _, sm = np.linalg.lstsq(W1, m1-b1, rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
A = np.column_stack([W1[:,i]*W1[:,j]*(1 if i==j else 2) for i,j in pairs])
s = np.linalg.svd(A, compute_uv=False)
q, _, rank, _ = np.linalg.lstsq(A, v1, rcond=1e-11)
Sigma = np.zeros((12,12))
for val,(i,j) in zip(q,pairs):
    Sigma[i,j] = Sigma[j,i] = val
print("Mean singular values:", sm)
print("Mean:", mu)
print("Mean residual max:", np.max(np.abs(W1@mu-(m1-b1))))
print("Covariance equation singular values:", s)
print("Covariance rank:", rank)
print("Variance residual max:", np.max(np.abs(A@q-v1)))
print("Candidate eigenvalues:", np.linalg.eigvalsh(Sigma))
print("Constant ranges:", {k:(float(np.min(W[k])),float(np.max(W[k]))) for k in W})
np.savez("/work/first_layer.npz", mu=mu, Sigma=Sigma, A=A, q=q, pairs=np.array(pairs))
