# WHY: Save the uniquely determined mean and covariance, and bound errors from the supplied moment precision.
import numpy as np

d = np.load("/work/linear_moments.npz")
A, ii, jj = d["A"], d["ii"], d["jj"]
mu = np.linalg.lstsq(W["W1"], W["m1"] - W["b1"], rcond=None)[0]
theta = np.linalg.solve(A, W["v1"])
Sigma = np.zeros((12, 12), dtype=np.float64)
Sigma[ii, jj] = theta
Sigma[jj, ii] = theta

relative_error = 1e-9 / (1.0 - 1e-9)
mu_error_bound = np.abs(np.linalg.pinv(W["W1"])) @ (relative_error * np.abs(W["m1"]))
Sigma_error_bound = np.abs(np.linalg.inv(A)) @ (relative_error * np.abs(W["v1"]))
print("Maximum mean error bound from moment precision:", mu_error_bound.max())
print("Maximum covariance-entry error bound from moment precision:", Sigma_error_bound.max())
print("Mean equation residual:", np.max(np.abs(W["W1"] @ mu + W["b1"] - W["m1"])))
print("Variance equation residual:", np.max(np.abs(A @ theta - W["v1"])))
print("Covariance minimum eigenvalue:", np.linalg.eigvalsh(Sigma)[0])
print("Maximum absolute submitted entry:", max(np.max(np.abs(mu)), np.max(np.abs(Sigma))))

assert mu_error_bound.max() < 0.001
assert Sigma_error_bound.max() < 0.001
assert np.linalg.eigvalsh(Sigma)[0] > 0
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
np.savez("/work/answer.npz", mu=mu.astype(np.float64), Sigma=Sigma)
