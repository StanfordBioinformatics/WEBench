# WHY: Inspect supplied normalization statistics and coordinate pairs to assess covariance-based sensor alignment.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=6, suppress=True, linewidth=140)
print("Available arrays:", sorted(W.keys()))
planes = np.asarray(W["planes"], dtype=int)
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pi = np.linalg.inv(P)
Qi = np.linalg.inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
print("planes:\n", planes)
print("source mean:", W["mu"])
print("aux mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("aux covariance eigenvalues:", np.linalg.eigvalsh(D))
print("source covariance:\n", C)
print("aux covariance:\n", D)
for b, ij in enumerate(planes):
    cs = C[np.ix_(ij,ij)]
    ds = D[np.ix_(ij,ij)]
    print("pair", b, "source block", cs, "target block", ds,
          "trace-based gain", np.sqrt(np.trace(ds)/np.trace(cs)))
np.savez("/work/statistics.npz", C=C, D=D, planes=planes,
         mu=np.asarray(W["mu"]), aux_mu=np.asarray(W["aux_mu"]))
