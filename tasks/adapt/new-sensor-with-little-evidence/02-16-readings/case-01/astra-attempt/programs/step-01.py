# WHY: Inspect supplied arrays and sensor summary statistics, without computing network activations or outputs.
import numpy as np
from pathlib import Path
print("arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
mu, P = np.asarray(W["mu"]), np.asarray(W["P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
X = np.asarray(W["deploy_x"])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, ddof=1)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes:", W["planes"])
print("source mean:", mu)
print("source std:", np.sqrt(np.diag(C)))
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("source correlation:\n", C / np.sqrt(np.outer(np.diag(C),np.diag(C))))
print("deploy mean:", m)
print("deploy std:", np.sqrt(np.diag(S)))
print("deploy covariance eigenvalues:", np.linalg.eigvalsh(S))
print("deploy correlation:\n", S / np.sqrt(np.outer(np.diag(S),np.diag(S))))
print("weight norms:", {k: float(np.linalg.norm(W[k])) for k in ("W1","b1","W2","b2","W3","b3")})
np.savez("/work/moments.npz", C=C, m=m, S=S, n=len(X))
