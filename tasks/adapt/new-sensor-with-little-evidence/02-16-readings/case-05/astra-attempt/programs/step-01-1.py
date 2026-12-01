# WHY: Inspect supplied arrays and compute means/covariances for sensor-map estimation; no network is evaluated.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
names=["mu","P","W1","b1","W2","b2","W3","b3","planes","deploy_x"]
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in names})
mu=np.asarray(W["mu"]); P=np.asarray(W["P"])
C=np.linalg.inv(P) @ np.linalg.inv(P).T
X=np.asarray(W["deploy_x"]); m=X.mean(axis=0); S=np.cov(X,rowvar=False,bias=False)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("planes",W["planes"])
print("mu",mu)
print("C eigenvalues",np.linalg.eigvalsh(C))
print("P eigenvalues",np.linalg.eigvalsh(P))
print("C",C)
print("deploy mean",m)
print("deploy sd",np.sqrt(np.diag(S)))
print("deploy covariance",S)
print("deploy eigenvalues",np.linalg.eigvalsh(S))
for k in ["W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k]);print(k,a.shape,"norm",np.linalg.norm(a),"range",a.min(),a.max())
np.savez("/work/statistics.npz",C=C,m=m,S=S)
