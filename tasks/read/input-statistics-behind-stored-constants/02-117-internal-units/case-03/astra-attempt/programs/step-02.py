# WHY: Save the uniquely recovered Gaussian parameters and verify their population-moment equations.
import numpy as np
D = np.load("/work/linear_moments.npz")
mu = np.array(D["mu"], dtype=np.float64)
Sigma = np.array(D["Sigma0"], dtype=np.float64)
Sigma = (Sigma + Sigma.T) / 2
assert mu.shape == (12,) and Sigma.shape == (12,12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert max(np.max(np.abs(mu)),np.max(np.abs(Sigma))) <= 1e6
assert np.linalg.eigvalsh(Sigma)[0] > 0
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
mean_error = W["W1"] @ mu + W["b1"] - W["m1"]
variance_error = np.einsum("ia,ab,ib->i", W["W1"], Sigma, W["W1"]) - W["v1"]
print("Saved /work/answer.npz")
print("Maximum mean-equation residual:", np.max(np.abs(mean_error)))
print("Maximum variance-equation residual:", np.max(np.abs(variance_error)))
print("Minimum covariance eigenvalue:", np.linalg.eigvalsh(Sigma)[0])
