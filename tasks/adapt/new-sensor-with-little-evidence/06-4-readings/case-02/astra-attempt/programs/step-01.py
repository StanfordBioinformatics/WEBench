# WHY: Inspect supplied weights and sensor summary statistics; no network is run.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max",np.min(a),np.max(a),
          "norm",np.linalg.norm(a))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
P=np.asarray(W["P"])
C=np.linalg.inv(P)@np.linalg.inv(P)
e,U=np.linalg.eigh(C)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("planes",W["planes"])
print("mu",W["mu"])
print("covariance eigenvalues",e)
print("covariance diagonal",np.diag(C))
print("covariance",C)
X=np.asarray(W["deploy_x"])
print("deploy_x",X)
print("deploy mean",X.mean(0))
print("deploy centered singular values",np.linalg.svd(X-X.mean(0),compute_uv=False))
print("source weight singular values")
for k in ["W1","W2","W3"]:
    print(k,np.linalg.svd(W[k],compute_uv=False))
