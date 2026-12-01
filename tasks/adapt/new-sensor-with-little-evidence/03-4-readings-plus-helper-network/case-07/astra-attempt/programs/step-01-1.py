# WHY: Inspect the supplied normalization statistics and coordinate-pair structure without running either network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", sorted(W.keys()))
planes = np.asarray(W["planes"], dtype=int)
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pi = np.linalg.inv(P)
Qi = np.linalg.inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
print("planes:\n", planes)
print("source mean:", W["mu"])
print("new-sensor mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(D))
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("source covariance:\n", C)
print("new covariance:\n", D)
for b, pair in enumerate(planes):
    cb = C[np.ix_(pair, pair)]
    db = D[np.ix_(pair, pair)]
    print("pair", b, "source eigs", np.linalg.eigvalsh(cb), "new eigs", np.linalg.eigvalsh(db),
          "trace gain estimate", np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/evidence.npz", **{k: np.asarray(v) for k,v in W.items()})
np.savez("/work/moments.npz", C=C, D=D, planes=planes)
