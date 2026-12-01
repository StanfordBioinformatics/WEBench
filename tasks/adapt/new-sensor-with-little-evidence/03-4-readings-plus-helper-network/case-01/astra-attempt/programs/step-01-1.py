# WHY: Inspect the normalization-derived covariances and coordinate pairs to assess structured sensor alignment.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=5, suppress=True, linewidth=160)
keys = ["mu","P","W1","b1","W2","b2","W3","b3","planes","deploy_x",
        "aux_mu","aux_P","aux_W1","aux_b1","aux_W2","aux_b2","aux_W3","aux_b3"]
np.savez("/work/evidence.npz", **{k: np.asarray(W[k]) for k in keys})
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pinv = np.linalg.inv(P)
Qinv = np.linalg.inv(Q)
C = Pinv @ Pinv.T
D = Qinv @ Qinv.T
planes = np.asarray(W["planes"]).astype(int)
print("Planes:\n", planes)
print("Source mean:", W["mu"])
print("Auxiliary mean:", W["aux_mu"])
print("Source covariance:\n", C)
print("Auxiliary covariance:\n", D)
print("Source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("Auxiliary covariance eigenvalues:", np.linalg.eigvalsh(D))
for b, ij in enumerate(planes):
    cb = C[np.ix_(ij,ij)]
    db = D[np.ix_(ij,ij)]
    print("Block",b, "source eigenvalues", np.linalg.eigvalsh(cb),
          "target eigenvalues",np.linalg.eigvalsh(db),
          "trace-ratio gain",np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/moments.npz", C=C, D=D, planes=planes)
