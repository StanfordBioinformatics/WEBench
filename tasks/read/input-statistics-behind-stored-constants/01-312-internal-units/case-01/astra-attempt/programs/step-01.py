# WHY: Solve weight-only equations W1 @ mu = m1-b1 and w_i.T @ Sigma @ w_i = v1; no network is evaluated.
import numpy as np

A = np.asarray(W["W1"], dtype=np.float64)
b = np.asarray(W["b1"], dtype=np.float64)
m = np.asarray(W["m1"], dtype=np.float64)
v = np.asarray(W["v1"], dtype=np.float64)

mu, _, rank_mu, s_mu = np.linalg.lstsq(A, m-b, rcond=None)
ij = [(i, j) for i in range(12) for j in range(i, 12)]
Q = np.column_stack([A[:, i]*A[:, j]*(1.0 if i == j else 2.0) for i, j in ij])
theta, _, rank_cov, s_cov = np.linalg.lstsq(Q, v, rcond=None)
Sigma = np.zeros((12, 12), dtype=np.float64)
for t, (i, j) in zip(theta, ij):
    Sigma[i, j] = Sigma[j, i] = t

print("mean rank:", rank_mu, "singular values:", s_mu)
print("covariance rank:", rank_cov, "singular values:", s_cov)
print("mean equation max residual:", np.max(np.abs(A @ mu - (m-b))))
print("variance equation max residual:", np.max(np.abs(Q @ theta-v)))
print("covariance eigenvalues:", np.linalg.eigvalsh(Sigma))
print("mu:", mu)
print("Sigma:\n", Sigma)
np.savez("/work/first_moments.npz", mu=mu, Sigma=Sigma)
