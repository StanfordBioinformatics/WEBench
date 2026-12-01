# WHY: Inspect supplied arrays and sensor summary statistics without running the network.
import numpy as np
from pathlib import Path
print("Arrays:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
P = np.asarray(W["P"])
Pinv = np.linalg.inv(P)
C = Pinv @ Pinv.T
X = np.asarray(W["deploy_x"])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, bias=True)
print("planes:", W["planes"])
print("source mu:", W["mu"])
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("source covariance:\n", np.round(C,4))
print("deployment covariance:\n", np.round(S,4))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source.npz", **{k:np.asarray(v) for k,v in W.items()})
np.savez("/work/stats.npz", C=C, m=m, S=S)
