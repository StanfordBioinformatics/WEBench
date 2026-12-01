# WHY: Save the recovered law and check its schema, definiteness, and sensitivity using only weight-derived moment equations.
import numpy as np

with np.load("/work/first_moments.npz") as f:
    mu = np.array(f["mu"], dtype=np.float64)
    Sigma = np.array(f["Sigma"], dtype=np.float64)

A = np.asarray(W["W1"], dtype=np.float64)
m = np.asarray(W["m1"], dtype=np.float64)
b = np.asarray(W["b1"], dtype=np.float64)
v = np.asarray(W["v1"], dtype=np.float64)
ij = [(i, j) for i in range(12) for j in range(i, 12)]
Q = np.column_stack([A[:, i]*A[:, j]*(1.0 if i == j else 2.0) for i, j in ij])
theta = np.array([Sigma[i, j] for i, j in ij])

eps = 1e-9/(1.0-1e-9)
mu_bound = np.max(np.abs(np.linalg.pinv(A)) @
                  (eps*np.abs(m) + np.abs(A @ mu-(m-b))))
cov_bound = np.max(np.abs(np.linalg.pinv(Q)) @
                   (eps*np.abs(v) + np.abs(Q @ theta-v)))

assert mu.shape == (12,) and Sigma.shape == (12, 12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert np.max(np.abs(mu)) <= 1e6 and np.max(np.abs(Sigma)) <= 1e6
assert np.array_equal(Sigma, Sigma.T)
np.linalg.cholesky(Sigma)
assert max(mu_bound, cov_bound) < 0.001

np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Maximum per-entry sensitivity bounds:", mu_bound, cov_bound)
print("Saved /work/answer.npz with float64 mu (12,) and Sigma (12,12).")
