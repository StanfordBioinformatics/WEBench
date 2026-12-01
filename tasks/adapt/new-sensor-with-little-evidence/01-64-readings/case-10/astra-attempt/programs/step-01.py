# WHY: Inspect source normalization and deployment summary statistics without running a network.
import numpy as np
from pathlib import Path
names = ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3", "planes", "deploy_x"]
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in names})
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P.T @ P)
X = np.asarray(W["deploy_x"])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, ddof=1)
np.savez("/work/moments.npz", C=C, m=m, S=S, n=np.int64(len(X)))
print("shapes", {k: np.shape(W[k]) for k in names})
print("planes", W["planes"])
print("source mu", mu)
print("deploy mean", m)
print("source covariance eigenvalues", np.linalg.eigvalsh(C))
print("deploy covariance eigenvalues", np.linalg.eigvalsh(S))
print("source covariance\n", np.round(C, 4))
print("deploy covariance\n", np.round(S, 4))
print("P symmetric residual", np.max(np.abs(P-P.T)))
print("weight norms", {k: float(np.linalg.norm(W[k])) for k in ["W1","b1","W2","b2","W3","b3"]})
