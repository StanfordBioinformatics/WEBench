# WHY: Inspect the supplied arrays and compute means/covariances for sensor calibration; no network is evaluated.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
print("arrays", {k: (np.asarray(v).shape, str(np.asarray(v).dtype)) for k, v in W.items()})
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
Q = np.linalg.inv(P)
C = Q @ Q.T
X = np.asarray(W["deploy_x"])
m = X.mean(axis=0)
S = (X-m).T @ (X-m) / len(X)
np.savez("/work/moments.npz", C=C, m=m, S=S, n=len(X))
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes", W["planes"])
print("source mean", mu)
print("deployment mean", m)
print("source covariance eigenvalues", np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues", np.linalg.eigvalsh(S))
print("source covariance", C)
print("deployment covariance", S)
print("weight norms", {k: float(np.linalg.norm(W[k])) for k in ["P","W1","b1","W2","b2","W3","b3"]})
