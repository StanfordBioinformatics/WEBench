# WHY: Recover the supplied covariance summaries and inspect whether they identify
# the six rotations and gains. This does not run either network.
import numpy as np
from scipy.linalg import eigh
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pi = np.linalg.inv(P)
Qi = np.linalg.inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
planes = np.asarray(W["planes"], dtype=int)
np.savez("/work/moments.npz", C=C, D=D, planes=planes,
         mu=W["mu"], nu=W["aux_mu"])
print("Planes:", planes)
print("Source mean:", W["mu"])
print("Auxiliary mean:", W["aux_mu"])
print("Source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("Auxiliary covariance eigenvalues:", np.linalg.eigvalsh(D))
print("Source covariance:\n", np.array2string(C, precision=4))
print("Auxiliary covariance:\n", np.array2string(D, precision=4))
for b, ids in enumerate(planes):
    c = C[np.ix_(ids, ids)]
    d = D[np.ix_(ids, ids)]
    print("Pair", b, "eigenvalues", np.linalg.eigvalsh(c), np.linalg.eigvalsh(d),
          "trace gain", np.sqrt(np.trace(d)/np.trace(c)))
