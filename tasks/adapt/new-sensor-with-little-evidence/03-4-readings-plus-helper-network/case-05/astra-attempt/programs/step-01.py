# WHY: Inspect the supplied covariance summaries and coordinate pairs without running either network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
planes = np.asarray(W["planes"], dtype=int)
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pinv = np.linalg.inv(P)
Qinv = np.linalg.inv(Q)
C = Pinv @ Pinv.T
D = Qinv @ Qinv.T
np.savez("/work/evidence.npz", **{k: np.asarray(v) for k, v in W.items()})
np.savez("/work/covariances.npz", C=C, D=D)
np.set_printoptions(precision=6, suppress=True, linewidth=150)
print("planes:\n", planes)
print("source mean:", W["mu"])
print("target mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("target covariance eigenvalues:", np.linalg.eigvalsh(D))
print("source covariance:\n", C)
print("target covariance:\n", D)
for k, p in enumerate(planes):
    Cs = C[np.ix_(p,p)]
    Ds = D[np.ix_(p,p)]
    print("pair",k, "source eig",np.linalg.eigvalsh(Cs),
          "target eig",np.linalg.eigvalsh(Ds),
          "trace gain estimate",np.sqrt(np.trace(Ds)/np.trace(Cs)))
