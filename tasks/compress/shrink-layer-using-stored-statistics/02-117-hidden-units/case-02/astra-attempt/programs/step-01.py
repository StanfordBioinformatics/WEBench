# WHY: Inspect the supplied weights and recover Gaussian parameters from their exact moment equations.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))

A = np.asarray(W["W1"])
d = A.shape[1]
mu, _, rank_mu, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
pairs = [(i, j) for i in range(d) for j in range(i, d)]
Q = np.column_stack([A[:, i] * A[:, j] * (1.0 if i == j else 2.0)
                     for i, j in pairs])
s, _, rank_cov, sv = np.linalg.lstsq(Q, W["v1"], rcond=None)
Sigma = np.zeros((d, d))
for value, (i, j) in zip(s, pairs):
    Sigma[i, j] = Sigma[j, i] = value

print("Mean equation rank:", rank_mu)
print("Mean equation residual:", np.linalg.norm(A @ mu + W["b1"] - W["m1"]))
print("Covariance equation rank:", rank_cov, "condition:", sv[0] / sv[-1])
print("Relative variance residual:", np.linalg.norm(Q @ s - W["v1"]) / np.linalg.norm(W["v1"]))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("mu:", mu)
print("rank and gate:", W["rank"], W["gate"])
np.savez("/work/gaussian.npz", mu=mu, Sigma=Sigma)
