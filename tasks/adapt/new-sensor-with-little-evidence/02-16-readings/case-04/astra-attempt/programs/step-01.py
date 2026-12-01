# WHY: Inspect source normalization and deployment mean/covariance to assess the sensor transformation; no network is evaluated.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", list(W.keys()))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
X = np.asarray(W["deploy_x"])
C = np.linalg.inv(P @ P)
m = X.mean(axis=0)
S = (X-m).T @ (X-m) / len(X)
print("planes:", W["planes"])
print("source mean:", mu)
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("source standard deviations:", np.sqrt(np.diag(C)))
print("deployment standard deviations:", np.sqrt(np.diag(S)))
print("source covariance:\n", C)
for name in ["W1", "W2", "W3"]:
    print(name, "singular values:", np.linalg.svd(W[name], compute_uv=False))
np.savez("/work/evidence_stats.npz", C=C, m=m, S=S, n=len(X))
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
