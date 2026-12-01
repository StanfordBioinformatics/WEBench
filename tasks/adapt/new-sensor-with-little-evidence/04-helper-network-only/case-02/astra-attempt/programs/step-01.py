# WHY: Inspect the supplied normalization statistics and coordinate pairs to assess covariance-based sensor alignment.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
mu = np.asarray(W["mu"])
mup = np.asarray(W["aux_mu"])
P = np.asarray(W["P"])
Pp = np.asarray(W["aux_P"])
Ci = np.linalg.inv(P)
Cpi = np.linalg.inv(Pp)
C = Ci @ Ci.T
Cp = Cpi @ Cpi.T
planes = np.asarray(W["planes"], dtype=int)
np.set_printoptions(precision=6, suppress=True, linewidth=150)
print("planes:", planes)
print("source mu:", mu)
print("aux mu:", mup)
print("P symmetry error:", np.max(np.abs(P-P.T)))
print("aux_P symmetry error:", np.max(np.abs(Pp-Pp.T)))
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("aux covariance eigenvalues:", np.linalg.eigvalsh(Cp))
print("source covariance:", C)
print("aux covariance:", Cp)
for b, inds in enumerate(planes):
    cb = C[np.ix_(inds, inds)]
    cpb = Cp[np.ix_(inds, inds)]
    print("pair", b, "block eigs", np.linalg.eigvalsh(cb), np.linalg.eigvalsh(cpb),
          "log gain (trace)", 0.5*np.log(np.trace(cpb)/np.trace(cb)))
np.savez("/work/source_stats.npz", mu=mu, mup=mup, C=C, Cp=Cp, planes=planes)
