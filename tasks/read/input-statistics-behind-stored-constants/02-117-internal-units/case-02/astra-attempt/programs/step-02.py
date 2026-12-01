# WHY: Save the uniquely recovered Gaussian law and bound sensitivity to moment errors.
import numpy as np

data = np.load("/work/linear_analysis.npz")
mu = np.array(data["mu"], dtype=np.float64)
Sigma = np.array(data["Sigma"], dtype=np.float64)
D = data["D"]
A = W["W1"]
ii, jj = np.triu_indices(12)

tol = 1e-9 / (1 - 1e-9)
mean_residual = A @ mu - (W["m1"] - W["b1"])
variance_residual = D @ Sigma[ii, jj] - W["v1"]
mean_bound = np.abs(np.linalg.pinv(A)) @ (
    np.abs(mean_residual) + tol * np.abs(W["m1"])
)
cov_bound = np.abs(np.linalg.pinv(D)) @ (
    np.abs(variance_residual) + tol * np.abs(W["v1"])
)

assert mu.shape == (12,) and Sigma.shape == (12, 12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert np.array_equal(Sigma, Sigma.T)
assert np.linalg.eigvalsh(Sigma)[0] > 0
assert max(np.max(np.abs(mu)), np.max(np.abs(Sigma))) < 1e6
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz")
print("Largest mean error bound from moment precision:", mean_bound.max())
print("Largest covariance-entry error bound from moment precision:", cov_bound.max())
print("Minimum covariance eigenvalue:", np.linalg.eigvalsh(Sigma)[0])
