# WHY: Save the uniquely recovered Gaussian moments and verify numerical accuracy and submission limits.
import numpy as np

r = np.load("/work/first_moments.npz")
mu = np.asarray(r["mu"], dtype=np.float64)
Sigma = np.asarray(r["Sigma"], dtype=np.float64)
Q = r["Q"]

relative_error = 1e-9 / (1 - 1e-9)
mu_bound = relative_error * (
    np.abs(np.linalg.pinv(W["W1"])) @ np.abs(W["m1"])
)
cov_bound = relative_error * (
    np.abs(np.linalg.pinv(Q)) @ np.abs(W["v1"])
)

assert mu.shape == (12,) and Sigma.shape == (12, 12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert np.max(np.abs(mu)) <= 1e6 and np.max(np.abs(Sigma)) <= 1e6
assert np.array_equal(Sigma, Sigma.T)
assert np.linalg.eigvalsh(Sigma).min() > 0
assert mu_bound.max() < 0.001 and cov_bound.max() < 0.001

np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz")
print("Maximum coordinate sensitivity to stated moment error:")
print("mu:", mu_bound.max(), "Sigma:", cov_bound.max())
print("Minimum covariance eigenvalue:", np.linalg.eigvalsh(Sigma).min())
