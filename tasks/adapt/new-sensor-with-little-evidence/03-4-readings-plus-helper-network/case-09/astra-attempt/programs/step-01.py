# WHY: Inspect normalization-derived covariances and the stated coordinate pairs to design a covariance-only sensor calibration.
import numpy as np
from pathlib import Path

print("keys:", list(W.keys()))
names = list(W.keys())
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in names})
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pinv = np.linalg.inv(P)
Qinv = np.linalg.inv(Q)
C = Pinv @ Pinv.T
D = Qinv @ Qinv.T
planes = np.asarray(W["planes"], dtype=int)
print("planes:", planes)
print("source mean:", W["mu"])
print("auxiliary mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(D))
for b, ij in enumerate(planes):
    cb = C[np.ix_(ij, ij)]
    db = D[np.ix_(ij, ij)]
    print("pair", b, "source block", cb, "new block", db, "trace-based gain", np.sqrt(np.trace(db)/np.trace(cb)))
print("source covariance:\n", np.array2string(C, precision=4))
print("new covariance:\n", np.array2string(D, precision=4))
np.savez("/work/covariances.npz", C=C, D=D, planes=planes)
