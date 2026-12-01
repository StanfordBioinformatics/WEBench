# WHY: Inspect the supplied arrays and compute sensor summary statistics; no network is evaluated.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))

mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
X = np.asarray(W["deploy_x"])
planes = np.asarray(W["planes"], dtype=int)
Pinv = np.linalg.inv(P)
C = Pinv @ Pinv.T
m = X.mean(axis=0)
S = (X-m).T @ (X-m) / (len(X)-1)
np.savez("/work/statistics.npz", mu=mu, C=C, m=m, S=S, planes=planes, n=len(X))
np.savez("/work/source.npz", **{k: W[k] for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.set_printoptions(precision=5, suppress=True, linewidth=150)
print("planes:", planes)
print("source mu:", mu)
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("source covariance:", C)
print("deployment covariance:", S)
print("P symmetry error:", np.max(np.abs(P-P.T)))
