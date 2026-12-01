# WHY: Inspect the source normalization and deployment summary statistics to assess the moment-based sensor transformation.
import numpy as np
from pathlib import Path
print("arrays:", sorted(W.keys()))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
X = np.asarray(W["deploy_x"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, ddof=1)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes:", W["planes"])
print("source mean:", mu)
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("source standard deviations:", np.sqrt(np.diag(C)))
print("deployment standard deviations:", np.sqrt(np.diag(S)))
print("source covariance:\n", C)
print("deployment covariance:\n", S)
print("source weight norms:", {k: float(np.linalg.norm(W[k])) for k in ("W1","b1","W2","b2","W3","b3")})
np.savez("/work/source_arrays.npz", **{k:np.array(v) for k,v in W.items()})
np.savez("/work/moments.npz", C=C, m=m, S=S)
