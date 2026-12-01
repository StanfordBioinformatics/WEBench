# WHY: Inspect supplied weights and sensor statistics; no network outputs or activations are computed.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()),float(a.max()), "norm",float(np.linalg.norm(a)))
np.savez('/work/source_arrays.npz', **{k: np.asarray(v) for k,v in W.items()})
P=np.asarray(W['P'])
Q=np.linalg.inv(P)
C=Q@Q.T
X=np.asarray(W['deploy_x'])
S=np.cov(X,rowvar=False,bias=True)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("mu",W["mu"])
print("planes",W["planes"])
print("source covariance eig",np.linalg.eigvalsh(C))
print("source covariance\n",C)
print("deploy mean",X.mean(0))
print("deploy covariance\n",S)
print("deploy covariance eig",np.linalg.eigvalsh(S))
print("deploy readings\n",X)
