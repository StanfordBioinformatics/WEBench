# WHY: Save the recovered law in the required schema and bound sensitivity to moment rounding.
import numpy as np
with np.load("/work/linear_solution.npz") as data:
    mu = np.array(data["mu"], dtype=np.float64)
    Sigma = np.array(data["Sigma"], dtype=np.float64)
    D = data["D"].copy()

assert mu.shape == (12,) and Sigma.shape == (12,12)
assert np.isfinite(mu).all() and np.isfinite(Sigma).all()
assert np.max(np.abs(mu)) <= 1e6 and np.max(np.abs(Sigma)) <= 1e6
assert np.array_equal(Sigma, Sigma.T)
assert np.linalg.eigvalsh(Sigma)[0] > 0

eps = 1e-9 / (1 - 1e-9)
mean_bound = eps * np.linalg.norm(W["m1"]) / np.linalg.svd(W["W1"], compute_uv=False)[-1]
cov_bound = eps * np.linalg.norm(W["v1"]) / np.linalg.svd(D, compute_uv=False)[-1]
print("Moment-rounding error bounds per entry:", mean_bound, cov_bound)
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz with exactly mu and Sigma, both float64.")
