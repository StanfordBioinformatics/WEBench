# WHY: Inspect the supplied normalization statistics to assess covariance-based recovery of the sensor transformation.
import numpy as np
from scipy.linalg import inv
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pi, Qi = inv(P), inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
planes = np.asarray(W["planes"], dtype=int)
print("Planes:", planes)
print("Source mean:", W["mu"])
print("Auxiliary mean:", W["aux_mu"])
print("Covariance eigenvalues, source:", np.linalg.eigvalsh(C))
print("Covariance eigenvalues, auxiliary:", np.linalg.eigvalsh(D))
print("Source covariance:\n", np.round(C, 4))
print("Auxiliary covariance:\n", np.round(D, 4))
for b, ij in enumerate(planes):
    c = C[np.ix_(ij, ij)]
    d = D[np.ix_(ij, ij)]
    print("Pair", b, "eigenvalues", np.linalg.eigvalsh(c), np.linalg.eigvalsh(d),
          "trace-based gain", np.sqrt(np.trace(d)/np.trace(c)))
np.savez("/work/statistics.npz", C=C, D=D, planes=planes,
         source_mu=W["mu"], target_mu=W["aux_mu"])
