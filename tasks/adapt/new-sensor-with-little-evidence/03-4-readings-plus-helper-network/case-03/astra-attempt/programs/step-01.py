# WHY: Recover source/auxiliary training covariances and inspect their
# identifiability under the stated pairwise rotation-and-gain mechanism.
import numpy as np
from pathlib import Path

print("keys:", sorted(W.keys()))
planes = np.asarray(W["planes"], dtype=int)
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
S = np.linalg.inv(P)
T = np.linalg.inv(Q)
C = S @ S.T
D = T @ T.T
np.savez("/work/statistics.npz", C=C, D=D, planes=planes,
         mu=W["mu"], aux_mu=W["aux_mu"])
print("planes:", planes)
print("source mean:", W["mu"])
print("auxiliary mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("auxiliary covariance eigenvalues:", np.linalg.eigvalsh(D))
print("source covariance:\n", np.round(C, 5))
print("auxiliary covariance:\n", np.round(D, 5))
for b, ij in enumerate(planes):
    Cs = C[np.ix_(ij, ij)]
    Ds = D[np.ix_(ij, ij)]
    print("pair", b, "eigenvalues", np.linalg.eigvalsh(Cs),
          np.linalg.eigvalsh(Ds),
          "gain from trace:", np.sqrt(np.trace(Ds)/np.trace(Cs)))
print("whitener symmetry errors:", np.max(np.abs(P-P.T)), np.max(np.abs(Q-Q.T)))
