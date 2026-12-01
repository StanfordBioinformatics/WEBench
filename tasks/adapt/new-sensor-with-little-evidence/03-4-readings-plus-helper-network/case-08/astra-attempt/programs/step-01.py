# WHY: Inspect weight-derived means and covariances to assess how to recover the sensor transform.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
S = np.linalg.inv(P)
T = np.linalg.inv(Q)
C = S @ S.T
D = T @ T.T
planes = np.asarray(W["planes"], dtype=int)
print("planes:", planes)
print("source mu:", W["mu"])
print("aux mu:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(D))
print("source covariance:\n", np.round(C, 4))
print("new covariance:\n", np.round(D, 4))
for p in planes:
    Cs, Ds = C[np.ix_(p,p)], D[np.ix_(p,p)]
    print("pair", p, "source eig", np.linalg.eigvalsh(Cs),
          "new eig", np.linalg.eigvalsh(Ds),
          "trace-based gain", np.sqrt(np.trace(Ds)/np.trace(Cs)))
np.savez("/work/statistics.npz", C=C, D=D, planes=planes)
