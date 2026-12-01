# WHY: Inspect normalization-derived means/covariances and the stated coordinate pairs,
# without computing any network outputs or activations.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("arrays:", sorted(W.keys()))
planes = np.asarray(W["planes"], dtype=int)
C = np.linalg.inv(W["P"])
C = C @ C.T
D = np.linalg.inv(W["aux_P"])
D = D @ D.T
np.savez("/work/moments.npz", C=C, D=D, mu=W["mu"], aux_mu=W["aux_mu"], planes=planes)
print("planes:\n", planes)
print("source mean:", W["mu"])
print("auxiliary mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(D))
print("source covariance:\n", np.round(C, 5))
print("new covariance:\n", np.round(D, 5))
for b, ij in enumerate(planes):
    print("pair", b, "source block", C[np.ix_(ij, ij)], "new block", D[np.ix_(ij, ij)])
