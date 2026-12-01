# WHY: Inspect and solve population-moment equations using only supplied weights and constants.
import numpy as np
from pathlib import Path

A = np.asarray(W["W1"])
b = np.asarray(W["b1"])
m = np.asarray(W["m1"])
v = np.asarray(W["v1"])
d = A.shape[1]
ii, jj = np.triu_indices(d)
Q = A[:, ii] * A[:, jj] * np.where(ii == jj, 1.0, 2.0)
mu, _, rank_mu, smu = np.linalg.lstsq(A, m-b, rcond=None)
q, _, rank_q, sq = np.linalg.lstsq(Q, v, rcond=None)
S = np.zeros((d, d))
S[ii, jj] = q
S[jj, ii] = q
print("keys:", list(W.keys()))
print("mean rank:", rank_mu, "singular values:", smu)
print("mean:", mu)
print("mean residual:", np.max(np.abs(A @ mu + b - m)))
print("covariance rank:", rank_q, "of", len(ii))
print("covariance singular values:", sq)
print("variance residual:", np.max(np.abs(Q @ q - v)))
print("covariance eigenvalues:", np.linalg.eigvalsh(S))
np.savez("/work/first_moments.npz", mu=mu, Sigma=S, Q=Q)
