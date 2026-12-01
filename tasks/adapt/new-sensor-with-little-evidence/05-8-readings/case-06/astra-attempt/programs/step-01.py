# WHY: Inspect weights and supplied-data summary statistics to plan an analytic sensor calibration.
import numpy as np
from pathlib import Path

print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (a.min(), a.max()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.solve(P, np.linalg.solve(P, np.eye(12)).T).T
e, U = np.linalg.eigh(C)
X = np.asarray(W["deploy_x"])
m = X.mean(0)
S = (X-m).T @ (X-m) / len(X)
np.set_printoptions(precision=5, linewidth=180, suppress=True)
print("planes", W["planes"])
print("mu", mu)
print("source covariance eigenvalues", e)
print("source covariance diagonal", C.diagonal())
print("source correlation", C/np.sqrt(C.diagonal()[:,None]*C.diagonal()[None,:]))
print("deploy mean", m)
print("deploy covariance diagonal", S.diagonal())
print("deploy covariance eigenvalues", np.linalg.eigvalsh(S))
print("deploy readings", X)
print("P symmetry error", np.linalg.norm(P-P.T))
print("weight singular values W1", np.linalg.svd(W["W1"],compute_uv=False))
np.savez("/work/summaries.npz", C=C, m=m, S=S, eigenvalues=e, U=U)
