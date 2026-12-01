# WHY: Inspect the supplied arrays and sensor summary statistics; no network is evaluated.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
D = np.asarray(W["deploy_x"])
print("planes", W["planes"])
print("mu", mu)
print("P symmetry", np.max(np.abs(P-P.T)))
print("C eig", np.linalg.eigvalsh(C))
print("C diagonal", np.diag(C))
print("C correlation\n", np.round(C/np.sqrt(np.outer(np.diag(C),np.diag(C))), 3))
print("deploy mean", D.mean(axis=0))
print("deploy sd", D.std(axis=0))
print("deploy singular values", np.linalg.svd(D-D.mean(axis=0),compute_uv=False))
print("deploy\n",D)
for k in ["W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k])
    print(k, a.shape, "norm", np.linalg.norm(a), "max", np.abs(a).max())
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W.keys()})
np.savez("/work/summaries.npz", C=C, m=D.mean(axis=0), S=np.cov(D,rowvar=False,bias=True))
