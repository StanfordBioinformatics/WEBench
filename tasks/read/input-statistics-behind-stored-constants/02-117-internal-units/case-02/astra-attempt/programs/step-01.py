# WHY: Inspect identifiability of the Gaussian law from first-layer population moments.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
A = np.asarray(W["W1"])
n = A.shape[1]
ii, jj = np.triu_indices(n)
D = A[:, ii] * A[:, jj] * np.where(ii == jj, 1.0, 2.0)
mu, _, rmu, smu = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
s, _, rcov, scov = np.linalg.lstsq(D, W["v1"], rcond=None)
S = np.zeros((n,n)); S[ii,jj] = s; S[jj,ii] = s
print("mean rank:", rmu, "singular values:", smu)
print("mean residual max:", np.max(np.abs(A @ mu + W["b1"] - W["m1"])))
print("covariance operator rank:", rcov, "of", len(ii))
print("covariance operator singular values:", scov)
print("variance residual max:", np.max(np.abs(D @ s - W["v1"])))
print("mu:", mu)
print("linear covariance eigenvalues:", np.linalg.eigvalsh(S))
print("g1 range:", np.min(W["g1"]), np.max(W["g1"]))
print("be1 range:", np.min(W["be1"]), np.max(W["be1"]))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/linear_analysis.npz", mu=mu, Sigma=S, D=D)
