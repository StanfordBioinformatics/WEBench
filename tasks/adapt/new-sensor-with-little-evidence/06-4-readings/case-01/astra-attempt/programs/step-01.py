# WHY: Inspect weight structure and supplied-data summaries to assess what sensor calibration can be inferred.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W.keys()})
for k in W.keys():
    v=np.asarray(W[k])
    print(k, v.shape, "range", np.min(v), np.max(v), "norm", np.linalg.norm(v))
mu=np.asarray(W["mu"]); P=np.asarray(W["P"])
C=np.linalg.inv(P) @ np.linalg.inv(P).T
X=np.asarray(W["deploy_x"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("mu",mu)
print("planes",W["planes"])
print("P symmetry error", np.linalg.norm(P-P.T))
print("covariance eigenvalues",np.linalg.eigvalsh(C))
print("C",C)
print("deploy mean",X.mean(axis=0))
print("deploy centered singular values",np.linalg.svd(X-X.mean(axis=0),compute_uv=False))
print("deploy covariance",(X-X.mean(axis=0)).T@(X-X.mean(axis=0))/4)
for k in ("W1","W2","W3"):
    print(k,"singular values",np.linalg.svd(W[k],compute_uv=False))
print("biases",W["b1"],W["b2"],W["b3"])
