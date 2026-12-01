# WHY: Save the uniquely recovered Gaussian law and validate its numerical accuracy and submission schema.
import numpy as np

with np.load("/work/first_layer.npz") as f:
    mu = np.array(f["mu"], dtype=np.float64)
    Sigma = np.array(f["Sigma"], dtype=np.float64)
    A = f["A"].copy()

mean_residual = np.max(np.abs(W["W1"] @ mu + W["b1"] - W["m1"]))
variance_residual = np.max(np.abs(np.einsum("ni,ij,nj->n", W["W1"], Sigma, W["W1"]) - W["v1"]))
eps = 1e-9 / (1 - 1e-9)
mean_error_bound = np.max(np.abs(np.linalg.pinv(W["W1"])) @ (eps * np.abs(W["m1"])))
cov_error_bound = np.max(np.abs(np.linalg.pinv(A)) @ (eps * np.abs(W["v1"])))

assert mu.shape == (12,) and Sigma.shape == (12,12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert max(np.max(np.abs(mu)), np.max(np.abs(Sigma))) <= 1e6
assert np.array_equal(Sigma, Sigma.T)
assert np.linalg.eigvalsh(Sigma)[0] > 0

np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz")
print("Maximum mean/variance residuals:", mean_residual, variance_residual)
print("Bounds from stated constant errors, excluding roundoff:", mean_error_bound, cov_error_bound)
print("Minimum covariance eigenvalue:", np.linalg.eigvalsh(Sigma)[0])
