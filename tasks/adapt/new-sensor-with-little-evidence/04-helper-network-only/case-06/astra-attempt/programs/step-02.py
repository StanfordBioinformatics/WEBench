# WHY: Recover source and new-sensor covariances to assess structured rotation-and-gain alignment.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True, linewidth=160)
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pi = np.linalg.inv(P)
Qi = np.linalg.inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
planes = np.asarray(W["planes"], dtype=int)
np.savez("/work/statistics.npz", C=C, D=D, planes=planes,
         mu=W["mu"], aux_mu=W["aux_mu"])
print("planes:", planes)
print("source mean:", W["mu"])
print("auxiliary mean:", W["aux_mu"])
print("normalizer symmetry errors:", np.max(abs(P-P.T)), np.max(abs(Q-Q.T)))
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(D))
for b, ids in enumerate(planes):
    cb = C[np.ix_(ids, ids)]
    db = D[np.ix_(ids, ids)]
    print("pair", b, "source", cb.ravel(), "new", db.ravel(),
          "trace gain", np.sqrt(np.trace(db)/np.trace(cb)))
order = planes.ravel()
print("source covariance in pair order:")
print(C[np.ix_(order, order)])
print("new covariance in pair order:")
print(D[np.ix_(order, order)])
