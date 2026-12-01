# WHY: Inspect the supplied normalization statistics and coordinate pairs; no network is evaluated.
import numpy as np
from scipy.linalg import eigh
np.set_printoptions(precision=6, suppress=True, linewidth=150)
print("keys:", sorted(W.keys()))
pairs = np.asarray(W["planes"], dtype=int)
P = W["P"]
Q = W["aux_P"]
Pi = np.linalg.inv(P)
Qi = np.linalg.inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
print("planes:\n", pairs)
print("source mean:", W["mu"])
print("auxiliary mean:", W["aux_mu"])
print("symmetry errors:", np.linalg.norm(P-P.T), np.linalg.norm(Q-Q.T))
print("source covariance eigenvalues:", eigh(C, eigvals_only=True))
print("new covariance eigenvalues:", eigh(D, eigvals_only=True))
print("source covariance:\n", C)
print("new covariance:\n", D)
for k, pair in enumerate(pairs):
    cs = C[np.ix_(pair,pair)]
    ds = D[np.ix_(pair,pair)]
    print("pair", k, "source eigs", eigh(cs,eigvals_only=True),
          "new eigs", eigh(ds,eigvals_only=True),
          "trace-based gain", np.sqrt(np.trace(ds)/np.trace(cs)))
np.savez("/work/moments.npz", C=C, D=D, pairs=pairs)
