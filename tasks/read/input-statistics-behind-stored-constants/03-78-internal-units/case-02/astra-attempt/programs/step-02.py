# WHY: Save the uniquely determined law and check sensitivity to normalization-constant errors.
import numpy as np

d = np.load("/work/linear_moments.npz")
A = np.asarray(W["W1"], dtype=np.float64)
Q = d["Q"]
ij = tuple(d["ij"])
mu = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)[0]
c = np.linalg.solve(Q, W["v1"])
Sigma = np.zeros((12, 12), dtype=np.float64)
Sigma[ij] = c
Sigma[(ij[1], ij[0])] = c

r_mu = A @ mu + W["b1"] - W["m1"]
r_cov = Q @ c - W["v1"]
eps = 1e-9 / (1 - 1e-9)
mu_bound = np.max(np.abs(np.linalg.pinv(A)) @
                  (eps * np.abs(W["m1"]) + np.abs(r_mu)))
cov_bound = np.max(np.abs(np.linalg.inv(Q)) @
                   (eps * np.abs(W["v1"]) + np.abs(r_cov)))

assert mu.shape == (12,) and Sigma.shape == (12, 12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert np.max(np.abs(mu)) <= 1e6 and np.max(np.abs(Sigma)) <= 1e6
assert np.array_equal(Sigma, Sigma.T)
assert np.min(np.linalg.eigvalsh(Sigma)) > 0
assert max(mu_bound, cov_bound) < 0.001

np.savez("/work/answer.npz", mu=mu.astype(np.float64), Sigma=Sigma)
print("Maximum first-moment residual:", np.max(np.abs(r_mu)))
print("Maximum variance-equation residual:", np.max(np.abs(r_cov)))
print("Entrywise error bounds from constant precision:", mu_bound, cov_bound)
print("Minimum covariance eigenvalue:", np.min(np.linalg.eigvalsh(Sigma)))
print("Saved /work/answer.npz")
