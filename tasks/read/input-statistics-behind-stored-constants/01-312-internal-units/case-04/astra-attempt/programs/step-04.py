# WHY: Save the uniquely recovered law and bound sensitivity to the stated moment precision.
import numpy as np

with np.load("/work/first_moment_solution.npz") as recovered:
    mu = np.array(recovered["mu"], dtype=np.float64)
    Sigma = np.array(recovered["Sigma"], dtype=np.float64)

A = W["W1"]
pairs = [(i, j) for i in range(12) for j in range(i, 12)]
Q = np.column_stack([A[:, i] * A[:, j] * (1.0 if i == j else 2.0)
                     for i, j in pairs])
relative_error = 1e-9 / (1.0 - 1e-9)
mu_error_bound = relative_error * np.linalg.norm(W["m1"]) / np.linalg.svd(A, compute_uv=False)[-1]
cov_error_bound = relative_error * np.linalg.norm(W["v1"]) / np.linalg.svd(Q, compute_uv=False)[-1]
print("Moment-precision contribution to mean error bound:", mu_error_bound)
print("Moment-precision contribution to covariance-entry error bound:", cov_error_bound)

assert mu.shape == (12,) and Sigma.shape == (12, 12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert np.max(np.abs(mu)) <= 1e6 and np.max(np.abs(Sigma)) <= 1e6
assert np.array_equal(Sigma, Sigma.T)
assert np.linalg.eigvalsh(Sigma)[0] > 0
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz")
