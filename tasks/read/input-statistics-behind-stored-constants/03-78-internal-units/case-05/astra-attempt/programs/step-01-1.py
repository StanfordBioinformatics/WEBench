# WHY: Recover the Gaussian mean and inspect identifiability of its covariance from exact first-layer moments.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
A = np.asarray(W["W1"])
d = A.shape[1]
mu, _, _, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
ii, jj = np.triu_indices(d)
Q = A[:, ii] * A[:, jj] * np.where(ii == jj, 1.0, 2.0)
U, s, Vt = np.linalg.svd(Q, full_matrices=True)
print("W1 singular values:", np.linalg.svd(A, compute_uv=False))
print("Covariance-system singular values:", s)
print("Mean:", mu)
print("Mean maximum residual:", np.max(np.abs(A @ mu + W["b1"] - W["m1"])))
q = np.linalg.lstsq(Q, W["v1"], rcond=None)[0]
S = np.zeros((d, d)); S[ii, jj] = q; S[jj, ii] = q
print("Covariance first-layer maximum residual:", np.max(np.abs(Q @ q - W["v1"])))
print("Covariance eigenvalues:", np.linalg.eigvalsh(S))
print("Array ranges:", {k: (float(np.min(v)), float(np.max(v))) for k, v in W.items()})
np.savez("/work/weights.npz", **W)
np.savez("/work/linear_analysis.npz", mu=mu, Q=Q, U=U, s=s, Vt=Vt, q=q)
