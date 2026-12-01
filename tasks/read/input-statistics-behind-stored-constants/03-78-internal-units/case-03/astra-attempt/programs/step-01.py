# WHY: Solve population-moment equations using only the supplied weights and constants.
import numpy as np
from pathlib import Path

w = W["W1"]
mu, _, _, _ = np.linalg.lstsq(w, W["m1"] - W["b1"], rcond=None)
ii, jj = np.triu_indices(12)
A = w[:, ii] * w[:, jj] * np.where(ii == jj, 1.0, 2.0)
u, s, vt = np.linalg.svd(A, full_matrices=True)
theta, _, rank, _ = np.linalg.lstsq(A, W["v1"], rcond=1e-12)
Sigma = np.zeros((12, 12))
Sigma[ii, jj] = theta
Sigma[jj, ii] = theta
print("W1 singular values:", np.linalg.svd(w, compute_uv=False))
print("Covariance-equation singular values:", s)
print("Covariance-equation rank:", rank)
print("Mean residual:", np.max(np.abs(w @ mu + W["b1"] - W["m1"])))
print("Variance residual:", np.max(np.abs(A @ theta - W["v1"])))
print("mu:", mu)
print("Candidate covariance eigenvalues:", np.linalg.eigvalsh(Sigma))
print("Ranges of constants:", {k: (float(np.min(W[k])), float(np.max(W[k]))) for k in ("v1", "g1", "be1", "v2")})
np.savez("/work/linear_moments.npz", mu=mu, Sigma=Sigma, theta=theta, A=A, singular_values=s, vt=vt, ii=ii, jj=jj)
