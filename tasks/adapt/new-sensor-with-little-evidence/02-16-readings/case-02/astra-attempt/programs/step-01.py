# WHY: Inspect supplied weights and sensor summary statistics; no network is run.
import numpy as np
from pathlib import Path
print("Keys:", list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, a.dtype, "range", (float(np.min(a)), float(np.max(a))))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
X = np.asarray(W["deploy_x"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
m = X.mean(0)
S = np.cov(X, rowvar=False, bias=True)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes:", W["planes"])
print("source mean:", mu)
print("deployment mean:", m)
print("source covariance:\n", C)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance:\n", S)
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("P symmetry residual:", np.linalg.norm(P-P.T))
np.savez("/work/evidence.npz", **{k: np.array(W[k]) for k in W},
         source_cov=C, deploy_mean=m, deploy_cov=S)
