# WHY: Save the uniquely recovered Gaussian law and bound sensitivity to the stated moment errors.
import numpy as np
d = np.load("/work/first_layer.npz")
mu = np.array(d["mu"], dtype=np.float64)
Sigma = np.array(d["Sigma"], dtype=np.float64)
assert mu.shape == (12,) and Sigma.shape == (12,12)
assert np.array_equal(Sigma, Sigma.T)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert max(np.max(np.abs(mu)), np.max(np.abs(Sigma))) <= 1e6
assert np.linalg.eigvalsh(Sigma)[0] > 0
eps = 1e-9 / (1-1e-9)
mu_bound = eps*np.linalg.norm(W["m1"])/np.linalg.svd(W["W1"], compute_uv=False)[-1]
sigma_bound = eps*np.linalg.norm(W["v1"])/d["s"][-1]
print("Per-entry mean error bound from moment uncertainty:", mu_bound)
print("Per-entry covariance error bound from moment uncertainty:", sigma_bound)
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz with exactly mu and Sigma, both float64.")
