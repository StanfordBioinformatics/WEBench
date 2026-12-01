# WHY: Recover the source and new-sensor covariance estimates from their
# normalization weights and inspect whether they identify the paired transforms.
import numpy as np
from scipy.linalg import solve

print("keys:", sorted(W.keys()))
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pinv = solve(P, np.eye(12), assume_a="pos")
Qinv = solve(Q, np.eye(12), assume_a="pos")
C = Pinv @ Pinv.T
D = Qinv @ Qinv.T
planes = np.asarray(W["planes"], dtype=int)
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("planes:\n", planes)
print("mu:", W["mu"])
print("aux_mu:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("aux covariance eigenvalues:", np.linalg.eigvalsh(D))
print("source covariance:\n", C)
print("aux covariance:\n", D)
for b, ij in enumerate(planes):
    B = C[np.ix_(ij, ij)]
    E = D[np.ix_(ij, ij)]
    print("pair", b, "source eig", np.linalg.eigvalsh(B),
          "aux eig", np.linalg.eigvalsh(E),
          "trace gain estimate", np.sqrt(np.trace(E) / np.trace(B)))
np.savez("/work/moments.npz", C=C, D=D, planes=planes,
         mu=np.asarray(W["mu"]), aux_mu=np.asarray(W["aux_mu"]))
