# WHY: Inspect the supplied means, coordinate pairs, and covariance structure to plan a statistics-only sensor alignment.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("Available arrays:", list(W.keys()))
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pi = np.linalg.inv(P)
Qi = np.linalg.inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
pairs = np.asarray(W["planes"], dtype=int)
np.savez("/work/statistics.npz", C=C, D=D, pairs=pairs,
         mu=W["mu"], aux_mu=W["aux_mu"])
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in
    ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3"]})
np.set_printoptions(precision=6, suppress=True, linewidth=180)
print("Pairs:\n", pairs)
print("Source mean:", W["mu"])
print("New-sensor mean:", W["aux_mu"])
print("Covariance eigenvalues, source:", np.linalg.eigvalsh(C))
print("Covariance eigenvalues, auxiliary:", np.linalg.eigvalsh(D))
print("Source covariance:\n", C)
print("Auxiliary covariance:\n", D)
for p in pairs:
    print("Pair", p, "source eigenvalues:", np.linalg.eigvalsh(C[np.ix_(p,p)]),
          "target eigenvalues:", np.linalg.eigvalsh(D[np.ix_(p,p)]))
