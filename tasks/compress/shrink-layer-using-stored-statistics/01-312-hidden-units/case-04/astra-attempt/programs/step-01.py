# WHY: Recover the Gaussian mean and covariance from weight-only moment identities.
import numpy as np
from scipy.linalg import lstsq

A = np.asarray(W["W1"])
mu, _, _, _ = lstsq(A, W["m1"] - W["b1"])
d = A.shape[1]
pairs = [(i,j) for i in range(d) for j in range(i,d)]
Q = np.column_stack([A[:,i]*A[:,j]*(1.0 if i == j else 2.0)
                     for i,j in pairs])
s, _, _, _ = lstsq(Q, W["v1"])
Sigma = np.zeros((d,d))
for z, (i,j) in zip(s,pairs):
    Sigma[i,j] = Sigma[j,i] = z
print("rank and gate:", W["rank"], W["gate"])
print("mean identity relative residual:",
      np.linalg.norm(A@mu + W["b1"] - W["m1"]) / np.linalg.norm(W["m1"]))
print("variance identity relative residual:",
      np.linalg.norm(Q@s-W["v1"]) / np.linalg.norm(W["v1"]))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
for name in ["g1","be1","g2","be2","v1","v2","W2"]:
    z = np.asarray(W[name])
    print(name, "shape", z.shape, "min/max", z.min(), z.max(),
          "norm", np.linalg.norm(z))
np.savez("/work/law.npz", mu=mu, Sigma=Sigma)
