# WHY: Recover the two empirical covariance matrices and inspect the stated coordinate pairs.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
names = ["mu","P","W1","b1","W2","b2","W3","b3","planes",
         "aux_mu","aux_P","aux_W1","aux_b1","aux_W2","aux_b2","aux_W3","aux_b3"]
np.savez("/work/supplied.npz", **{k: np.array(W[k]) for k in names})
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pinv = np.linalg.inv(P)
Qinv = np.linalg.inv(Q)
C = Pinv @ Pinv.T
D = Qinv @ Qinv.T
np.savez("/work/moments.npz", C=C, D=D)
np.set_printoptions(precision=6, suppress=True, linewidth=150)
print("planes:\n", W["planes"])
print("mu:", W["mu"])
print("aux_mu:", W["aux_mu"])
print("covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(D))
print("C:\n", C)
print("D:\n", D)
for b, ij in enumerate(np.asarray(W["planes"], dtype=int)):
    print("pair", b, "source block eigenvalues", np.linalg.eigvalsh(C[np.ix_(ij,ij)]),
          "new block eigenvalues", np.linalg.eigvalsh(D[np.ix_(ij,ij)]))
