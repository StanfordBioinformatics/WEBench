# WHY: Analyze weight-only population-moment equations and their identifiability.
import numpy as np
from pathlib import Path

A = np.asarray(W["W1"])
d = A.shape[1]
pairs = [(i, j) for i in range(d) for j in range(i, d)]
Q = np.column_stack([A[:, i] * A[:, j] * (1.0 if i == j else 2.0)
                     for i, j in pairs])
mu, _, rmu, smu = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
theta, _, rcov, scov = np.linalg.lstsq(Q, W["v1"], rcond=None)
Sigma = np.zeros((d, d), dtype=np.float64)
for t, (i, j) in zip(theta, pairs):
    Sigma[i, j] = Sigma[j, i] = t
print("Mean rank:", rmu, "singular values:", smu)
print("Covariance rank:", rcov, "singular values:", scov)
print("Mean equation max residual:", np.max(np.abs(A @ mu - (W["m1"] - W["b1"]))))
print("Variance equation max residual:", np.max(np.abs(Q @ theta - W["v1"]))))
print("mu:", mu)
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
np.savez("/work/first_moment_solution.npz", mu=mu, Sigma=Sigma)
