# WHY: Inspect the supplied arrays and sensor summary statistics; no network is evaluated.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
names = ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3", "planes", "deploy_x"]
np.savez("/work/source_data.npz", **{k: np.asarray(W[k]) for k in names})
mu, P, X = W["mu"], W["P"], W["deploy_x"]
Q = np.linalg.inv(P)
C = Q @ Q.T
mean = X.mean(axis=0)
S = np.cov(X, rowvar=False, bias=True)
np.set_printoptions(precision=5, suppress=True, linewidth=170)
print("planes", W["planes"])
print("mu", mu)
print("deploy mean", mean)
print("source std", np.sqrt(np.diag(C)))
print("deploy std", np.sqrt(np.diag(S)))
print("C eigenvalues", np.linalg.eigvalsh(C))
print("S eigenvalues", np.linalg.eigvalsh(S))
print("source covariance\n", C)
print("deploy covariance\n", S)
for k in ["W1", "b1", "W2", "b2", "W3", "b3"]:
    v = W[k]
    print(k, v.shape, "range", (v.min(), v.max()), "norm", np.linalg.norm(v))
np.savez("/work/stats.npz", C=C, S=S, mean=mean, mu=mu, Q=Q)
