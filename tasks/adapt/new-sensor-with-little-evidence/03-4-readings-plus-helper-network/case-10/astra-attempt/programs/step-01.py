# WHY: Inspect covariance information encoded in the supplied normalization weights.
import numpy as np
from pathlib import Path

C = np.linalg.solve(W["P"], np.eye(12))
C = C @ C.T
Cp = np.linalg.solve(W["aux_P"], np.eye(12))
Cp = Cp @ Cp.T
pairs = np.asarray(W["planes"], dtype=int)

np.set_printoptions(precision=6, suppress=True, linewidth=150)
print("pairs:", pairs)
print("source mean:", W["mu"])
print("new-sensor mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(Cp))
print("source covariance:\n", C)
print("new covariance:\n", Cp)
for b, ids in enumerate(pairs):
    cb = C[np.ix_(ids, ids)]
    db = Cp[np.ix_(ids, ids)]
    print("pair", b, "source block eigenvalues", np.linalg.eigvalsh(cb),
          "new block eigenvalues", np.linalg.eigvalsh(db),
          "trace gain", np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/moments.npz", C=C, Cp=Cp, pairs=pairs)
np.savez("/work/source_arrays.npz", **{k: np.array(W[k]) for k in
    ["mu","P","W1","b1","W2","b2","W3","b3","aux_mu"]})
