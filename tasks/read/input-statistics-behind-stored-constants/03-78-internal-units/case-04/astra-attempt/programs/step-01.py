# WHY: Inspect the linear equations for Gaussian mean and covariance using only the supplied weights and moment constants.
import numpy as np
from pathlib import Path
print("Arrays:", list(W.keys()))
A = np.asarray(W["W1"])
pairs = [(i, j) for i in range(12) for j in range(i, 12)]
Q = np.column_stack([A[:, i] * A[:, j] * (1.0 if i == j else 2.0) for i, j in pairs])
sa = np.linalg.svd(A, compute_uv=False)
sq = np.linalg.svd(Q, compute_uv=False)
print("W1 singular values:", sa)
print("Covariance-equation singular values:", sq)
mu, _, _, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
s, _, rank, _ = np.linalg.lstsq(Q, W["v1"], rcond=None)
Sigma = np.zeros((12, 12))
for val, (i, j) in zip(s, pairs):
    Sigma[i,j] = Sigma[j,i] = val
print("Mean:", mu)
print("Mean residual max:", np.max(np.abs(A @ mu + W["b1"] - W["m1"])))
print("Covariance rank:", rank)
print("Covariance residual max:", np.max(np.abs(Q @ s - W["v1"])))
print("Covariance eigenvalues:", np.linalg.eigvalsh(Sigma))
print("Covariance:", Sigma)
np.savez("/work/initial.npz", mu=mu, Sigma=Sigma, Q=Q)
