# WHY: Inspect the supplied normalization statistics and coordinate pairs;
# this computes only weight-derived means and covariances.
import numpy as np
from pathlib import Path

def get_cov(P):
    Q = np.linalg.inv(np.asarray(P))
    return Q @ Q.T

C = get_cov(W["P"])
D = get_cov(W["aux_P"])
planes = np.asarray(W["planes"], dtype=int)
print("planes:\n", planes)
print("mu:", W["mu"])
print("aux_mu:", W["aux_mu"])
print("C eigenvalues:", np.linalg.eigvalsh(C))
print("D eigenvalues:", np.linalg.eigvalsh(D))
print("C:\n", np.round(C, 5))
print("D:\n", np.round(D, 5))
for b, ij in enumerate(planes):
    cb, db = C[np.ix_(ij,ij)], D[np.ix_(ij,ij)]
    print("pair", b, "Cblock eig", np.linalg.eigvalsh(cb),
          "Dblock eig", np.linalg.eigvalsh(db),
          "trace gain", np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/statistics.npz", C=C, D=D, planes=planes,
         mu=W["mu"], aux_mu=W["aux_mu"])
print("Available arrays:", list(W.keys()))
